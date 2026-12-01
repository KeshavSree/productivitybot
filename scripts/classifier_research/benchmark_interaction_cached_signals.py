"""Reuse label-independent Luna predicates; apply the explicit homework rule first."""

import argparse
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from tabicl import TabICLClassifier
from .benchmark_interaction_risk import cats, titles, features, partitions, save
from .report_interaction_risk import homework
from .benchmark_task_signals import signals
from .benchmark_interaction_signals import probabilities, predict


def run(checkpoint, seeds):
    torch.set_num_threads(2)
    h = np.array([homework(t, c) for t, c in zip(titles, cats)])
    from .benchmark_interaction_risk import rows

    z = np.zeros((len(rows), 16))
    z[~h] = signals(
        [
            {"input": {"title": r["task"], "category": r["board_category"] or None}}
            for i, r in enumerate(rows)
            if not h[i]
        ]
    )
    cat = np.array(cats).reshape(-1, 1)
    lr = lambda: LogisticRegression(C=2, max_iter=500)
    for seed in seeds:
        parts = {
            key: []
            for key in [
                "cached_logistic",
                "cached_logistic_blend",
                "cached_forest",
                "cached_forest_blend",
                "cached_catboost",
                "cached_catboost_blend",
                "cached_tabicl",
                "cached_tabicl_blend",
            ]
        }
        for train, test in partitions(seed):
            tr = train[~h[train]]
            te = test[~h[test]]
            if not len(te):
                for key in parts:
                    parts[key].append((test, np.full((len(test), 2), 3)))
                continue
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
                cat[tr]
            )
            x = np.column_stack([z, enc.transform(cat)])
            a, b = features(tr, te)
            lexical = probabilities(lr, a, b, tr)
            for name, fn in [
                ("logistic", lr),
                (
                    "forest",
                    lambda: RandomForestClassifier(n_estimators=180, random_state=42),
                ),
                (
                    "catboost",
                    lambda: CatBoostClassifier(
                        iterations=160,
                        depth=3,
                        learning_rate=0.05,
                        verbose=False,
                        allow_writing_files=False,
                        thread_count=2,
                    ),
                ),
                (
                    "tabicl",
                    lambda: TabICLClassifier(
                        model_path=checkpoint,
                        allow_auto_download=False,
                        device="cpu",
                        n_jobs=2,
                        n_estimators=4,
                        random_state=42,
                    ),
                ),
            ]:
                p = probabilities(fn, x[tr], x[te], tr)
                for suffix, out in [("", p), ("_blend", (p + lexical) / 2)]:
                    pred = np.full((len(test), 2), 3)
                    pred[~h[test]] = predict(out)
                    parts.setdefault("cached_" + name + suffix, []).append((test, pred))
        for k, values in parts.items():
            save(k, seed, values)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument(
        "--seeds", nargs="+", default=["42", "17", "91", "family", "category"]
    )
    a = p.parse_args()
    run(a.checkpoint, a.seeds)
