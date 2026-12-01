"""Kernel and reduced-dimensional classical controls; feature transforms fit within fold."""

import numpy as np
from sklearn.svm import SVC
from sklearn.decomposition import TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from .benchmark_interaction_risk import partitions, features, heads, save


def run(seed):
    parts = {}
    for tr, te in partitions(seed):
        a, b = features(tr, te)

        def put(name, model, u, v):
            parts.setdefault(name, []).append((te, heads(model, u, v, tr)))

        for k in ("rbf", "poly"):
            put("svc_" + k, lambda: SVC(kernel=k, degree=2, C=3), a, b)
        svd = TruncatedSVD(n_components=12, random_state=42)
        x = svd.fit_transform(a)
        z = svd.transform(b)
        scale = StandardScaler().fit(x)
        x, z = scale.transform(x), scale.transform(z)
        for name, model in [
            (
                "lda",
                lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
            ),
            ("gaussian_nb", GaussianNB),
            ("logistic", lambda: LogisticRegression(C=1)),
            (
                "gradient_boost",
                lambda: GradientBoostingClassifier(
                    n_estimators=50, max_depth=2, random_state=42
                ),
            ),
        ]:
            put("svd_" + name, model, x, z)
    for name, values in parts.items():
        save(name, seed, values)


if __name__ == "__main__":
    for seed in ("42", "17", "91", "family", "category", "731", "2029", "3991"):
        run(seed)
