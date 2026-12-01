"""Offline rubric hypotheses, supervised task signals and inner-fold stacking."""

import argparse
import json
import re
from pathlib import Path
import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.decomposition import PCA
from tabicl import TabICLClassifier
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .benchmark_interaction_risk import (
    OUT,
    cats,
    features,
    groups,
    partitions,
    save,
    texts,
    titles,
    y,
)
from .benchmark_task_signals import ATTRIBUTES

HYPOTHESES = [
    "An assistant can finish the entire task independently using information in connected systems.",
    "An assistant needs clarification or more instructions from the user to complete the task.",
    "The user must personally do this digital task; an assistant can only help prepare.",
    "The task requires someone to do something in person in the physical world.",
    "The task is low risk, read-only or an easily reversible minor personal change.",
    "The task involves routine coordination with others or a moderately complex reversible change.",
    "The task has high stakes, important professional outreach, valuable production data, or irreversible consequences.",
]


def signal_matrix(checkpoint):
    import hashlib

    hyps = HYPOTHESES + list(ATTRIBUTES.values())
    key = hashlib.sha256(
        json.dumps([str(checkpoint), texts, hyps]).encode()
    ).hexdigest()[:12]
    cache = OUT / f"signals-{key}.npy"
    if cache.exists():
        return np.load(cache)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True
    ).eval()
    ent = next(i for i, v in model.config.id2label.items() if v.lower() == "entailment")
    result = []
    with torch.inference_mode():
        for i, text in enumerate(texts):
            premise = "My task: " + text
            x = tok(
                [premise] * len(hyps),
                hyps,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            result.append(model(**x).logits.float().softmax(-1)[:, ent].numpy())
    result = np.asarray(result)
    np.save(cache, result)
    return result


def probabilities(factory, a, b, tr):
    factors = []
    for j, size in enumerate((4, 3)):
        model = factory().fit(a, y[tr, j])
        p = np.zeros((len(b.toarray()) if hasattr(b, "toarray") else len(b), size))
        p[:, model.classes_.astype(int) - 1] = model.predict_proba(b)
        factors.append(p)
    return np.hstack(factors)


def predict(p):
    return np.column_stack([p[:, :4].argmax(1) + 1, p[:, 4:].argmax(1) + 1])


def run(args):
    torch.set_num_threads(3)
    z = signal_matrix(args.checkpoint)
    homework = np.array(
        [
            bool(
                re.search(r"\b(?:homework|hw\d*)\b", t, re.I)
                or (
                    re.match(r"^(CS|STAT) \d+", c)
                    and re.search("project|presentation", t, re.I)
                )
            )
            for t, c in zip(titles, cats)
        ]
    )
    lr = lambda: LogisticRegression(C=3, max_iter=500)
    cat = lambda: CatBoostClassifier(
        iterations=120,
        depth=3,
        verbose=False,
        thread_count=2,
        allow_writing_files=False,
    )
    tab = lambda: TabICLClassifier(
        model_path=str(args.tabicl),
        allow_auto_download=False,
        device="cpu",
        n_jobs=2,
        n_estimators=4,
        random_state=42,
    )

    def base(tr, te):
        a, b = features(tr, te)
        return np.hstack(
            [probabilities(lr, a, b, tr), probabilities(lr, z[tr], z[te], tr)]
        )

    for seed in args.seeds:
        results = {}
        for tr, te in partitions(seed):

            def put(name, p):
                results.setdefault(name, []).append((te, p))

            put("zero_nli", predict(z[te, :7]))
            for name, factory in [
                ("signal_logistic", lr),
                ("signal_catboost", cat),
                ("signal_tabicl", tab),
            ]:
                put(name, predict(probabilities(factory, z[tr], z[te], tr)))
            q = base(tr, te)
            put("signal_blend", predict((q[:, :7] + q[:, 7:]) / 2))
            inner = np.zeros((len(tr), 14))
            for fit, val in GroupKFold(4).split(tr, groups=groups[tr]):
                inner[val] = base(tr[fit], tr[val])
            for name, model in [("stack_logistic", lr), ("stack_catboost", cat)]:
                put(
                    name,
                    predict(
                        probabilities(
                            model,
                            np.column_stack([inner, z[tr]]),
                            np.column_stack([q, z[te]]),
                            tr,
                        )
                    ),
                )
        for name, parts in results.items():
            save(name, seed, parts)
            save(
                name + "_hw",
                seed,
                [(te, np.where(homework[te, None], 3, p)) for te, p in parts],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("tabicl", type=Path)
    p.add_argument(
        "--seeds", nargs="+", default=["42", "17", "91", "family", "category"]
    )
    run(p.parse_args())
