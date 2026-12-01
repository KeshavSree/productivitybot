"""Compare the revised rubric on held-out tasks. Scores and predictions stay local."""

import argparse
import csv
import hashlib
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC
from tara.rating_model import CHOICES, HEADS, INSTRUCTION, feature_matrices

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/labeling"
OUT = Path(os.environ.get("TARA_FACTOR_RESULTS", DATA / "interaction-risk-evaluation"))
OUT.mkdir(exist_ok=True)
# Historical scorecards and fold assignments use the original snapshot.
dataset_path = Path(os.environ.get("TARA_FACTOR_DATASET", OUT / "original-88.csv"))
with dataset_path.open() as source:
    rows = list(csv.DictReader(source))
titles = [r["task"] for r in rows]
cats = [r["board_category"] or "(none)" for r in rows]
texts = [f"{t} [SEP] Category: {c}" for t, c in zip(titles, cats)]
y = np.array(
    [[int(r[k]) for k in ("necessary_human_interaction", "risk")] for r in rows]
)
names = list(HEADS)
choices = [list(options) for options in CHOICES]
instruction = INSTRUCTION
groups = np.array([re.sub(r"[\W_]+", " ", t.casefold()).strip() for t in titles])


def partitions(seed):
    g = groups.copy().astype(object)
    if seed == "family":
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(
            titles
        )
        from scipy.sparse.csgraph import connected_components

        _, g = connected_components(cosine_similarity(v) >= 0.35, directed=False)
        g = np.array([str(k) if t else "blank" for k, t in zip(g, titles)])
    if seed == "category":
        g = np.array(cats, dtype=object)
        for title in set(groups):
            inds = np.where(groups == title)[0]
            if len(inds) > 1:
                cluster = set(g[inds])
                g[np.isin(g, list(cluster))] = min(cluster)
    for tr, te in GroupKFold(
        5, shuffle=True, random_state=int(seed) if seed.isnumeric() else 42
    ).split(y, groups=g):
        assert set(groups[tr]).isdisjoint(groups[te])
        yield tr, te


def features(tr, te):
    return feature_matrices(titles, cats, tr, te)


def save(method, seed, parts):
    pred = np.zeros_like(y)
    seen = []
    for te, values in parts:
        pred[te] = values
        seen.extend(te)
    assert sorted(seen) == list(range(len(y))) and np.all(pred >= 0)
    (OUT / f"{method}_{seed}.json").write_text(
        json.dumps(dict(ids=[r["task_id"] for r in rows], predictions=pred.tolist()))
    )
    print(
        method,
        seed,
        (pred == y).sum(axis=0),
        np.all(pred == y, axis=1).sum(),
        flush=True,
    )


def heads(model, a, b, tr):
    return np.stack(
        [model().fit(a, y[tr, j]).predict(b).reshape(-1) for j in range(2)], axis=1
    )


def local(seed, checkpoint):
    from catboost import CatBoostClassifier
    import torch
    from transformers import AutoTokenizer, AutoModel
    from .benchmark_sentence_encoder import embed, adapted

    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)(
        texts, padding=True, truncation=True, return_tensors="pt"
    )
    torch.set_num_threads(3)
    with torch.no_grad():
        vec = embed(
            AutoModel.from_pretrained(checkpoint, local_files_only=True).eval(), tok
        ).numpy()
    parts = {}
    for fold, (tr, te) in enumerate(partitions(seed)):
        a, b = features(tr, te)

        def put(name, values):
            parts.setdefault(name, []).append((te, values))

        lr = lambda: LogisticRegression(C=5, max_iter=800)
        for name, model in [
            ("majority", lambda: DummyClassifier(strategy="most_frequent")),
            ("lexical_logistic", lr),
            ("svm", lambda: LinearSVC(C=1)),
            ("naive_bayes", MultinomialNB),
            (
                "knn",
                lambda: KNeighborsClassifier(5, weights="distance", metric="cosine"),
            ),
            (
                "forest",
                lambda: RandomForestClassifier(n_estimators=150, random_state=42),
            ),
            (
                "mlp",
                lambda: MLPClassifier(
                    hidden_layer_sizes=(32,), random_state=42, max_iter=400
                ),
            ),
        ]:
            put(name, heads(model, a, b, tr))
        put("minilm", heads(lr, vec[tr], vec[te], tr))
        put(
            "semantic_knn",
            heads(
                lambda: KNeighborsClassifier(5, weights="distance", metric="cosine"),
                vec[tr],
                vec[te],
                tr,
            ),
        )
        put(
            "catboost",
            heads(
                lambda: CatBoostClassifier(
                    iterations=100,
                    depth=3,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=3,
                ),
                vec[tr],
                vec[te],
                tr,
            ),
        )
        for mode in ("direct", "contrastive"):
            u, v = adapted(
                checkpoint,
                tok,
                tr,
                te,
                y - 1,
                dict(zip(names, choices)),
                mode,
                torch.device("cpu"),
                42 + fold,
            )
            put("minilm_" + mode, heads(lr, u, v, tr))
    for name, values in parts.items():
        save(name, seed, values)


def parse_answers(answers):
    pred, prob = [], []
    for name, labels in zip(names, choices):
        item = next(x for x in answers if x["name"] == name)
        if item.get("type") == "refusal":
            pred.append(0)
            prob.extend([0.0] * len(labels))
            continue
        val = int(item["choice"])
        assert 1 <= val <= len(labels)
        pred.append(val)
        mapping = {int(x["value"]): x["probability"] for x in item["probabilities"]}
        prob.extend(mapping[i + 1] for i in range(len(labels)))
    return dict(pred=pred, prob=prob)


def hosted(seed, methods):
    from dotenv import dotenv_values
    from scripts.benchmark_luna_folds import query

    key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    directory = OUT / "requests"
    directory.mkdir(exist_ok=True)
    for method in methods:
        parts = []
        prob = np.zeros((len(y), 7))
        for tr, te in partitions(seed):
            a, b = features(tr, te)
            sim = cosine_similarity(b, a)

            def predict(item):
                j, i = item
                candidates = tr[np.argsort(-sim[j], kind="stable")[:12]]
                if method == "random":
                    candidates = random.Random(42 + int(i)).sample(list(tr), 12)
                if method == "zero":
                    candidates = []
                if method == "all":
                    candidates = tr
                if method == "reverse":
                    candidates = candidates[::-1]

                def fields(idx):
                    return {"title": titles[idx], "category": cats[idx]}

                ex = [
                    dict(**fields(k), interaction=str(y[k, 0]), risk=str(y[k, 1]))
                    for k in candidates
                ]
                body = dict(
                    model="gpt-6-luna",
                    input=instruction
                    + "\n"
                    + json.dumps(dict(examples=ex, target=fields(i))),
                    questions=[
                        dict(
                            type="choice",
                            name=n,
                            instructions="Rate " + n,
                            choices=[
                                dict(value=str(idx + 1), description=s)
                                for idx, s in enumerate(ss)
                            ],
                        )
                        for n, ss in zip(names, choices)
                    ],
                )
                encoded = json.dumps(body).encode()
                file = directory / (hashlib.sha256(encoded).hexdigest() + ".json")
                if file.exists():
                    return json.loads(file.read_text())
                answers = query(encoded, key)
                result = parse_answers(answers)
                tmp = file.with_suffix(f".{int(i)}.tmp")
                tmp.write_text(json.dumps(result))
                os.replace(tmp, file)
                return result

            with ThreadPoolExecutor(5) as pool:
                vals = list(pool.map(predict, enumerate(te)))
            parts.append((te, [v["pred"] for v in vals]))
            prob[te] = [v["prob"] for v in vals]
        np.save(OUT / f"luna-{method}-{seed}.npy", prob)
        save("luna_" + method, seed, parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["local", "hosted"])
    parser.add_argument(
        "--seeds", nargs="+", default=["42", "17", "91", "family", "category"]
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--methods", nargs="+", default=["zero", "nearest", "random", "all", "reverse"]
    )
    args = parser.parse_args()
    for seed in args.seeds:
        if args.mode == "local":
            local(seed, args.checkpoint)
        else:
            hosted(seed, args.methods)
