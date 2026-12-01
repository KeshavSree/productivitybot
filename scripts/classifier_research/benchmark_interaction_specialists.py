"""Choose factor specialists inside each training fold; includes hard-vote and blends."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
from .benchmark_interaction_risk import (
    rows,
    titles,
    cats,
    y,
    groups,
    features,
    partitions,
    save,
)
from .benchmark_task_signals import signals
from .report_interaction_risk import homework


def probabilities(factory, a, b, tr, j):
    m = factory().fit(a, y[tr, j])
    p = np.zeros((b.shape[0], (4, 3)[j]))
    p[:, m.classes_ - 1] = m.predict_proba(b)
    return p


def run(seeds=("42", "17", "91", "family", "category", "731", "2029", "3991")):
    h = np.array([homework(t, c) for t, c in zip(titles, cats)])
    z = np.zeros((len(y), 16))
    z[~h] = signals(
        [
            {"input": {"title": r["task"], "category": r["board_category"] or None}}
            for i, r in enumerate(rows)
            if not h[i]
        ]
    )

    def predictions(tr, te):
        a, b = features(tr, te)
        c = np.array(cats)[:, None]
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(c[tr])
        x = np.column_stack([z, enc.transform(c)])
        kernel = cosine_similarity(b, a)
        result = [[], []]
        for j in (0, 1):

            def lr():
                return LogisticRegression(C=3, max_iter=500)

            l = probabilities(lr, a, b, tr, j)
            s = probabilities(lr, x[tr], x[te], tr, j)
            w = np.maximum(kernel, 0) ** 3
            neigh = (w @ np.eye((4, 3)[j])[y[tr, j] - 1] + 0.05) / (
                w.sum(1)[:, None] + 0.05 * (4, 3)[j]
            )
            for u, v in [
                (1, 0),
                (0.75, 0.25),
                (0.5, 0.5),
                (0.25, 0.75),
                (0, 1),
                (0.25, 0.25),
                (0, 0),
            ]:
                result[j].append(l * u + s * v + neigh * (1 - u - v))
        return result

    for seed in seeds:
        parts = {key: [] for key in ["specialists", "uniform_blend", "hard_vote"]}
        for train, test in partitions(seed):
            tr = train[~h[train]]
            te = test[~h[test]]
            if not len(te):
                for key in parts:
                    parts[key].append((test, np.full((len(test), 2), 3)))
                continue
            inner = [np.zeros(7), np.zeros(7)]
            for fit, val in GroupKFold(4).split(tr, groups=groups[tr]):
                preds = predictions(tr[fit], tr[val])
                for j in (0, 1):
                    for k, p in enumerate(preds[j]):
                        inner[j][k] -= np.log(
                            np.maximum(p[np.arange(len(val)), y[tr[val], j] - 1], 1e-6)
                        ).sum()
            preds = predictions(tr, te)
            for name in ["specialists", "uniform_blend", "hard_vote"]:
                tmp = np.full((len(test), 2), 3)
                for j in (0, 1):
                    if name == "specialists":
                        p = preds[j][np.argmin(inner[j])]
                    elif name == "uniform_blend":
                        p = np.mean([preds[j][k] for k in (0, 4, 6)], axis=0)
                    else:
                        p = np.mean(
                            [
                                np.eye((4, 3)[j])[preds[j][k].argmax(1)]
                                for k in (0, 4, 6)
                            ],
                            axis=0,
                        )
                    tmp[~h[test], j] = p.argmax(1) + 1
                parts.setdefault(name, []).append((test, tmp))
        for name, values in parts.items():
            save(name, seed, values)


if __name__ == "__main__":
    run()
