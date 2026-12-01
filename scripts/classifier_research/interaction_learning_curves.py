"""Training vs validation scores and data-size curves for classical models."""

import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from .benchmark_interaction_risk import (
    groups,
    titles,
    cats,
    partitions,
    features,
    OUT,
    y,
)
from .report_interaction_risk import homework


def run():
    rows = []
    hw = np.array([homework(t, c) for t, c in zip(titles, cats)])
    models = {
        "logistic": lambda: LogisticRegression(C=4, max_iter=500),
        "svm": lambda: LinearSVC(C=1),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=150, random_state=42
        ),
        "naive_bayes": MultinomialNB,
        "tree": lambda: DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=2, random_state=42
        ),
    }
    for seed in ("42", "17", "91"):
        for fold, (pool, te) in enumerate(partitions(seed)):
            shuffled = np.random.default_rng(int(seed) + fold).permutation(
                np.unique(groups[pool])
            )
            for frac in (0.25, 0.5, 0.75, 1.0):
                tr = pool[
                    np.isin(groups[pool], shuffled[: round(len(shuffled) * frac)])
                ]
                a, b = features(tr, te)
                for name, factory in models.items():
                    m = [factory().fit(a, y[tr, j]) for j in (0, 1)]

                    def hits(indices, matrix):
                        v = np.stack([model.predict(matrix) for model in m], axis=1)
                        v[hw[indices]] = 3
                        return int((v == y[indices]).sum())

                    rows.append(
                        dict(
                            method=name,
                            seed=seed,
                            fold=fold + 1,
                            share=frac,
                            train_tasks=len(tr),
                            validation_tasks=len(te),
                            train_correct=hits(tr, a),
                            validation_correct=hits(te, b),
                        )
                    )
    with (OUT / "learning-curves.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for name in models:
        for frac in (0.25, 0.5, 0.75, 1.0):
            sample = [r for r in rows if r["method"] == name and r["share"] == frac]
            rate = lambda a, b: round(
                sum(r[a] for r in sample) / sum(2 * r[b] for r in sample) * 100, 2
            )
            print(
                name,
                frac,
                rate("train_correct", "train_tasks"),
                rate("validation_correct", "validation_tasks"),
            )


if __name__ == "__main__":
    run()
