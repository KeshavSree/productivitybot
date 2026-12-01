"""Ablations, demonstration retrieval, calibration and honest stacking on the new rubric."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from dotenv import dotenv_values
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from tara.rating_model import encode_decision
from scripts.benchmark_luna_folds import query
from .benchmark_interaction_risk import (
    OUT,
    ROOT,
    cats,
    choices,
    features,
    groups,
    instruction,
    names,
    partitions,
    save,
    titles,
    y,
)


def local(tr, te):
    a, b = features(tr, te)
    p = np.zeros((len(te), 7))
    for j, offset in enumerate((0, 4)):
        m = LogisticRegression(C=5, max_iter=500).fit(a, y[tr, j])
        p[:, m.classes_ - 1 + offset] = m.predict_proba(b)
    return p


def decode(p):
    return np.column_stack(
        [np.where(col.sum(1) > 0, col.argmax(1) + 1, 0) for col in (p[:, :4], p[:, 4:])]
    )


def classify(tr, te, mode, token, errors=None, cache_dir=None):
    a, b = features(tr, te)
    sim = cosine_similarity(b, a)
    if mode == "retrieve_titles":
        tv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        train = tv.fit_transform([titles[i] for i in tr])
        sim = cosine_similarity(tv.transform([titles[i] for i in te]), train)
    if mode == "learned":
        l, r = np.triu_indices(len(tr), 1)
        ok = groups[tr[l]] != groups[tr[r]]
        l, r = l[ok], r[ok]
        tt = cosine_similarity(a)
        cs = np.array(cats)
        pair = np.stack([tt[l, r], cs[tr[l]] == cs[tr[r]]], axis=1)
        evalpair = np.stack([sim, cs[te, None] == cs[tr]], axis=-1)
        sim = np.mean(
            [
                LogisticRegression(C=1)
                .fit(pair, y[tr[l], j] == y[tr[r], j])
                .predict_proba(evalpair.reshape(-1, 2))[:, 1]
                .reshape(sim.shape)
                for j in (0, 1)
            ],
            axis=0,
        )
    directory = OUT / "requests" if cache_dir is None else cache_dir
    directory.mkdir(exist_ok=True)

    def call(item):
        j, i = item
        rank = np.argsort(-sim[j], kind="stable")
        size = {"four": 4, "twentyeight": 28}.get(mode, 12)
        if mode == "central":
            rank = np.argsort(-cosine_similarity(a).mean(0), kind="stable")
        if mode.startswith("bag"):
            pool = np.random.default_rng(int(mode[-1]) + int(tr.sum())).choice(
                len(tr), int(0.7 * len(tr)), replace=False
            )
            rank = rank[np.isin(rank, pool)]
        if mode == "riskcoverage":
            reps = [
                next((k for k in rank if y[tr[k], 1] == v), None) for v in (1, 2, 3)
            ]
            reps = [k for k in reps if k is not None]
            rank = list(dict.fromkeys([*reps, *rank]))
        if mode == "corrections" and errors is not None:
            rank = list(dict.fromkeys([*[k for k in rank if errors[k]][:4], *rank]))

        if mode == "reverse":
            rank = rank[:size][::-1]

        def fields(idx):
            obj = {"title": titles[idx], "category": cats[idx]}
            if mode == "title_only":
                obj.pop("category")
            if mode == "category_only":
                obj.pop("title")
            return obj

        demo = [
            dict(**fields(k), interaction=str(y[k, 0]), risk=str(y[k, 1]))
            for k in tr[rank[:size]]
        ]
        ins = instruction
        if mode in ("full_rubric", "full_rubric_zero"):
            if mode == "full_rubric_zero":
                demo = []
            ins += (
                " Apply the owner's rules. Interaction 1 includes digital tasks that would work with a human-linkable system. "
                "Access is assumed. No further questions, instructions, chats or unwritten skills should be needed. "
                "2 means the agent can finish well after clarification or after the person supplies a missing skill or prompt. "
                "3 means the task is digital but assistance is the limit, because of complexity or the humanity required. "
                "4 means a human must physically do something to finish. Classify the end goal. "
                "Risk 1 includes simple reversible UI changes in my own ecosystem, personal calendar events, research and read-only triage. "
                "2 includes easily reversible external coordination with zero material consequences, inviting friends to shop, "
                "emails to unimportant recipients, and complex personal PRs touching inconsequential databases. "
                "3 includes important emails, important coffee-chat invites, irreversible deletions, or changes risking valuable "
                "production data, especially ClubRecruiter. Use 3 for risks outside levels 1 and 2. Homework is always 3,3."
            )
        if mode == "analogies":
            ins += " Use the examples as analogies. Identify the intent, action, and consequences before assigning the two ratings."
        if mode == "prior":
            counts = [
                np.bincount(y[tr, j], minlength=size_ + 1)[1:].tolist()
                for j, size_ in enumerate((4, 3))
            ]
            ins += (
                " Training label frequencies in numeric order for interaction and risk: "
                + json.dumps(counts)
            )
        if mode == "corrections":
            ins += " Some examples were difficult for an earlier classifier. Pay attention to the human label patterns in these examples."
        fields_target = fields(i) if mode != "null" else {"title": "", "category": ""}
        encoded = encode_decision(demo, fields_target, ins)
        file = directory / (hashlib.sha256(encoded).hexdigest() + ".json")
        if file.exists():
            return json.loads(file.read_text())["prob"]
        if token is None:
            raise RuntimeError("Missing cached prediction during offline replay")
        answers = query(encoded, token)
        from .benchmark_interaction_risk import parse_answers

        data = parse_answers(answers)
        result, p = data["pred"], data["prob"]
        tmp = file.with_suffix(f".{os.getpid()}-{i}.tmp")
        tmp.write_text(json.dumps(dict(pred=result, prob=p)))
        os.replace(tmp, file)
        return p

    with ThreadPoolExecutor(5) as pool:
        return np.array(list(pool.map(call, enumerate(te))))


def run(seed, methods, stack):
    token = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    parts = {}
    for fold, (tr, te) in enumerate(partitions(seed)):

        def put(name, prob):
            parts.setdefault("luna_" + name, []).append((te, decode(prob)))

        base = classify(tr, te, "nearest", token)
        lex = local(tr, te)
        put("equal_blend", (base + lex) / 2)
        out = {}
        for m in methods:
            val = classify(tr, te, m, token)
            out[m] = val
            if m == "null":
                put("null_calibrated", base / np.maximum(val, 0.025) ** 0.5)
            else:
                put(m, val)
        bags = [v for k, v in out.items() if k.startswith("bag")]
        if bags:
            bag = np.mean([base, *bags], axis=0)
            put("bag3_average" if len(bags) == 2 else "bag_average", bag)
            put("bag3_blend" if len(bags) == 2 else "bag_blend", 0.7 * bag + 0.3 * lex)
        if stack:
            from catboost import CatBoostClassifier

            inner = np.zeros((len(tr), 14))
            for fit, valid in GroupKFold(4).split(tr, groups=groups[tr]):
                inner[valid] = np.column_stack(
                    [
                        classify(tr[fit], tr[valid], "nearest", token),
                        local(tr[fit], tr[valid]),
                    ]
                )
            target = np.column_stack([base, lex])
            errors = np.any(decode(inner[:, :7]) != y[tr], axis=1)
            put("error_memory", classify(tr, te, "corrections", token, errors))
            for learner in ("catboost", "logistic"):
                p = np.zeros((len(te), 7))
                for j, off in enumerate((0, 4)):
                    model = (
                        CatBoostClassifier(
                            iterations=120,
                            depth=3,
                            thread_count=2,
                            verbose=False,
                            allow_writing_files=False,
                        )
                        if learner == "catboost"
                        else LogisticRegression(C=1)
                    )
                    model.fit(inner, y[tr, j])
                    p[:, model.classes_.astype(int) - 1 + off] = model.predict_proba(
                        target
                    )
                put("crossfit_" + learner, p)
            calibrated = base.copy()
            for pos, v in enumerate(target):
                ns = np.argsort(np.linalg.norm(inner**0.5 - v**0.5, axis=1))[:12]
                for j, (s, e) in enumerate(((0, 4), (4, 7))):
                    calibrated[pos, s:e] *= (
                        (np.bincount(y[tr[ns], j] - 1, minlength=e - s) + 1)
                        / (inner[ns, s:e].sum(0) + 1)
                    ) ** 0.5
            put("residual_neighbors", calibrated)
        print(seed, "fold", fold + 1, "complete", flush=True)
    for n, p in parts.items():
        save(n, seed, p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="*", default=[])
    p.add_argument("--seeds", nargs="+", default=["42"])
    p.add_argument("--stack", action="store_true")
    args = p.parse_args()
    for s in args.seeds:
        run(s, args.methods, args.stack)
