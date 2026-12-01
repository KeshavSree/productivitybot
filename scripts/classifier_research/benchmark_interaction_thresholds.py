"""Evaluate the physical-action predicate and training-selected high-risk thresholds."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder
from .benchmark_interaction_risk import (
    partitions,
    features,
    cats,
    titles,
    rows,
    groups,
    y,
    save,
)
from .benchmark_task_signals import signals, ATTRIBUTES
from .report_interaction_risk import homework


def run(seeds=("42", "17", "91", "family", "category", "731", "2029", "3991")):
    h = np.array([homework(t, c) for t, c in zip(titles, cats)])
    z = np.zeros((len(y), len(ATTRIBUTES)))
    z[~h] = signals(
        [
            {"input": dict(title=r["task"], category=r["board_category"] or None)}
            for i, r in enumerate(rows)
            if not h[i]
        ]
    )
    physical = z[:, list(ATTRIBUTES).index("physical")]

    def prob(tr, te):
        a, b = features(tr, te)
        cat = np.array(cats)[:, None]
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(
            cat[tr]
        )
        x = np.column_stack([z, encoder.transform(cat)])
        out = []
        for j, dim in enumerate((4, 3)):
            both = np.zeros((len(te), dim))
            for u, v in [(a, b), (x[tr], x[te])]:
                m = LogisticRegression(C=3, max_iter=400).fit(u, y[tr, j])
                both[:, m.classes_ - 1] += 0.5 * m.predict_proba(v)
            out.append(both)
        return out

    for seed in seeds:
        parts = {k: [] for k in ("physical_guard", "risk_threshold", "risk_recall")}
        for train, test in partitions(seed):
            tr = train[~h[train]]
            te = test[~h[test]]
            pred = np.full((len(test), 2), 3)
            if not len(te):
                for v in parts.values():
                    v.append((test, pred))
                continue
            ip, rp = prob(tr, te)
            pred[~h[test], 0] = np.where(physical[te] >= 0.8, 4, ip.argmax(1) + 1)
            pred[~h[test], 1] = rp.argmax(1) + 1
            parts["physical_guard"].append((test, pred.copy()))
            validation = np.zeros((len(tr), 3))
            for fit, val in GroupKFold(4).split(tr, groups=groups[tr]):
                validation[val] = prob(tr[fit], tr[val])[1]
            for name, cost in [("risk_threshold", 1), ("risk_recall", 2)]:
                candidates = [1, 0.85, 1.2, 1.5, 2]

                def loss(weight):
                    miss = validation.__mul__([1, 1, weight]).argmax(1) + 1 != y[tr, 1]
                    return (miss * np.where(y[tr, 1] == 3, cost, 1)).sum()

                weight = min(candidates, key=loss)
                pred[~h[test], 1] = (rp * [1, 1, weight]).argmax(1) + 1
                parts[name].append((test, pred.copy()))
        for name, records in parts.items():
            save(name, seed, records)


if __name__ == "__main__":
    run()
