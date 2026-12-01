"""Verify split membership and compute paired, title-cluster uncertainty and class counts."""

import csv
import json
import re
from collections import Counter
import numpy as np
from .benchmark_interaction_risk import OUT, titles, cats, groups, rows, y
from .report_interaction_risk import homework
from sklearn.metrics import confusion_matrix


def main():
    folds = json.loads((OUT / "validation-folds.json").read_text())
    ids = [r["task_id"] for r in rows]
    index = {v: i for i, v in enumerate(ids)}
    homework_mask = np.array([homework(t, c) for t, c in zip(titles, cats)])
    for seed, parts in folds.items():
        assert sorted(i for fold in parts for i in fold) == sorted(ids)
        for fold in parts:
            mask = np.isin(ids, fold)
            assert set(groups[mask]).isdisjoint(groups[~mask])
            if seed == "category":
                assert set(np.array(cats)[mask]).isdisjoint(np.array(cats)[~mask])
    cl = np.unique(groups)
    rng = np.random.default_rng(20261125)
    draws = rng.integers(0, len(cl), size=(12000, len(cl)))
    n = np.array([sum(groups == g) for g in cl])

    def compare(a, b):
        delta = a - b
        summed = np.array([delta[groups == g].sum() for g in cl])
        boot = summed[draws].sum(1) / n[draws].sum(1)
        return [
            round(100 * v, 2)
            for v in (delta.mean(), *np.quantile(boot, [0.025, 0.975]))
        ]

    def load(method, seeds):
        out = []
        for seed in seeds:
            v = json.loads((OUT / f"{method}_{seed}.json").read_text())
            assert v["ids"] == ids
            pred = np.asarray(v["predictions"])
            assert pred.shape == (88, 2) and np.all((pred >= 0) & (pred <= [4, 3]))
            out.append(np.where(homework_mask[:, None], 3, pred))
        return np.stack(out)

    methods = [
        "reverse_equal_blend",
        "two_order_blend",
        "luna_equal_blend",
        "nested_linear",
        "linear_svm",
        "random_forest",
    ]
    out = {}
    for name, seeds in [
        ("development", ["42", "17", "91"]),
        ("additional", ["731", "2029", "3991"]),
    ]:
        stats = {}
        acc = {}
        for method in methods:
            if not all((OUT / f"{method}_{s}.json").exists() for s in seeds):
                continue
            p = load(method, seeds)
            ok = p == y
            acc[method] = ok.mean(axis=(0, 2))
            stats[method] = dict(
                total=ok.sum(axis=(1, 2)).tolist(),
                both=ok.all(axis=2).sum(1).tolist(),
                no_homework=float(ok[:, ~homework_mask].mean()),
                exclude_ambiguous=float(
                    ok[:, [i not in (12, 14, 59) for i in range(len(y))]].mean()
                ),
                confusion=[
                    confusion_matrix(
                        np.tile(y[:, j], len(seeds)),
                        p[:, :, j].flatten(),
                        labels=range(1, d + 1),
                    ).tolist()
                    for j, d in enumerate((4, 3))
                ],
            )
        for a in ("reverse_equal_blend", "two_order_blend", "luna_equal_blend"):
            if a in acc:
                stats[a]["versus_nested_linear_pp"] = compare(
                    acc[a], acc["nested_linear"]
                )
        out[name] = stats
    (OUT / "paired-audit.json").write_text(json.dumps(out, indent=2))
    print("Checked", len(folds), "split assignments and", len(ids), "task IDs")


if __name__ == "__main__":
    main()
