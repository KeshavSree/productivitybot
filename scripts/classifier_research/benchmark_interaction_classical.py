"""Classical ML comparisons and nested per-factor regularization selection."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics.pairwise import cosine_similarity
from .benchmark_interaction_risk import features, groups, partitions, save, y, heads


def run(seed):
    parts = {}
    for tr, te in partitions(seed):
        a, b = features(tr, te)

        def put(name, p):
            parts.setdefault(name, []).append((te, p))

        for name, make in [
            ("linear_svm", lambda: LinearSVC(C=1)),
            ("ridge", lambda: RidgeClassifier(alpha=1)),
            ("bernoulli_nb", BernoulliNB),
            ("complement_nb", ComplementNB),
            ("multinomial_nb", MultinomialNB),
            ("centroid", NearestCentroid),
            ("nearest1", lambda: KNeighborsClassifier(n_neighbors=1, metric="cosine")),
            (
                "nearest5",
                lambda: KNeighborsClassifier(
                    n_neighbors=5, metric="cosine", weights="distance"
                ),
            ),
            (
                "decision_tree",
                lambda: DecisionTreeClassifier(
                    max_depth=4, min_samples_leaf=2, random_state=42
                ),
            ),
            (
                "random_forest",
                lambda: RandomForestClassifier(n_estimators=150, random_state=42),
            ),
            (
                "extra_trees",
                lambda: ExtraTreesClassifier(n_estimators=150, random_state=42),
            ),
        ]:
            put(name, heads(make, a, b, tr))

        def candidates():
            return [
                cls(C=c, class_weight=w, max_iter=1000)
                for cls in (LogisticRegression, LinearSVC)
                for c in (0.2, 1, 5)
                for w in (None, "balanced")
            ]

        for j in range(2):
            correct = np.zeros(12)
            for fit, val in GroupKFold(4).split(tr, groups=groups[tr]):
                u, v = features(tr[fit], tr[val])
                for k, m in enumerate(candidates()):
                    correct[k] += (
                        m.fit(u, y[tr[fit], j]).predict(v) == y[tr[val], j]
                    ).sum()
            chosen = candidates()[correct.argmax()]
            pred = chosen.fit(a, y[tr, j]).predict(b)
            if j == 0:
                joint = np.zeros((len(te), 2), dtype=int)
            joint[:, j] = pred
        put("nested_linear", joint)
    for name, values in parts.items():
        save(name, seed, values)


if __name__ == "__main__":
    for seed in ["42", "17", "91", "family", "category", "731", "2029", "3991"]:
        run(seed)
