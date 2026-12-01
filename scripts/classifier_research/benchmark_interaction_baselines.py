"""Fast controls for rubric, category, and dependence between the two target labels."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import GroupKFold
from .benchmark_interaction_risk import (
    groups,
    cats,
    titles,
    features,
    partitions,
    save,
    y,
    heads,
)


def run(seed):
    results = {}
    lr = lambda: LogisticRegression(C=4, max_iter=500)
    for tr, te in partitions(seed):

        def put(name, values):
            results.setdefault(name, []).append((te, values))

        a, b = features(tr, te)
        put(
            "baseline_majority",
            np.tile([np.bincount(y[tr, j]).argmax() for j in range(2)], (len(te), 1)),
        )
        joint = y[tr, 0] * 10 + y[tr, 1]
        result = lr().fit(a, joint).predict(b)
        put("joint_lexical", np.column_stack([result // 10, result % 10]))
        put("lexical", heads(lr, a, b, tr))
        cat = np.array(cats)[:, None]
        enc = OneHotEncoder(handle_unknown="ignore").fit(cat[tr])
        put(
            "category_only",
            heads(lr, enc.transform(cat[tr]), enc.transform(cat[te]), tr),
        )
        vec = TfidfVectorizer(ngram_range=(3, 5), analyzer="char_wb")
        a, b = vec.fit_transform([titles[i] for i in tr]), vec.transform(
            [titles[i] for i in te]
        )
        put("title_only", heads(lr, a, b, tr))
    for name, values in results.items():
        save(name, seed, values)


if __name__ == "__main__":
    for seed in ["42", "17", "91", "family", "category"]:
        run(seed)
