"""Offline semantic, learned-neighbor, profile and bagging comparisons."""

import argparse
import re
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer
from .benchmark_sentence_encoder import embed
from .benchmark_interaction_risk import (
    cats,
    features,
    groups,
    partitions,
    save,
    titles,
    texts,
    y,
)
from .benchmark_interaction_signals import probabilities, predict


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModel.from_pretrained(args.checkpoint, local_files_only=True).eval()
    with torch.inference_mode():
        vals = [
            embed(
                model,
                tok(
                    texts[i : i + 8], padding=True, truncation=True, return_tensors="pt"
                ),
            ).numpy()
            for i in range(0, len(y), 8)
        ]
    vec = np.vstack(vals)
    del model
    cat = np.array(cats)
    lr = lambda: LogisticRegression(C=8, max_iter=500)

    def base(tr, te):
        a, b = features(tr, te)
        return (
            probabilities(lr, a, b, tr) + probabilities(lr, vec[tr], vec[te], tr)
        ) / 2

    for seed in args.seeds:
        parts = {}
        for fold, (tr, te) in enumerate(partitions(seed)):

            def put(name, p):
                parts.setdefault(name, []).append((te, p))

            a, b = features(tr, te)
            lex = cosine_similarity(b, a)
            sem = vec[te] @ vec[tr].T
            put("gte_logistic", predict(probabilities(lr, vec[tr], vec[te], tr)))
            blend = base(tr, te)
            put("gte_lexical_blend", predict(blend))
            rng = np.random.default_rng(300 + fold)
            bag = np.mean(
                [
                    base(rng.choice(tr, size=int(len(tr) * 0.7), replace=False), te)
                    for _ in range(5)
                ],
                axis=0,
            )
            put("gte_bag5", predict(bag))
            inner = np.zeros((len(tr), 7))
            for fit, val in GroupKFold(4).split(tr, groups=groups[tr]):
                inner[val] = base(tr[fit], tr[val])
            meta = probabilities(lambda: LogisticRegression(C=1), inner, blend, tr)
            put("gte_stacked", predict(meta))
            corrected = blend.copy()
            for pos, row in enumerate(blend):
                near = np.argsort(np.linalg.norm(inner**0.5 - row**0.5, axis=1))[:12]
                for j, (start, end) in enumerate(((0, 4), (4, 7))):
                    hits = np.bincount(y[tr[near], j] - 1, minlength=end - start)
                    corrected[pos, start:end] *= (
                        (1 + hits) / (1 + inner[near, start:end].sum(0))
                    ) ** 0.5
            put("gte_residual_neighbors", predict(corrected))
            idx, kdx = np.triu_indices(len(tr), 1)
            ok = groups[tr[idx]] != groups[tr[kdx]]
            idx, kdx = idx[ok], kdx[ok]
            train = np.column_stack(
                [
                    cosine_similarity(a)[idx, kdx],
                    (vec[tr] @ vec[tr].T)[idx, kdx],
                    cat[tr[idx]] == cat[tr[kdx]],
                ]
            )
            test = np.stack([lex, sem, cat[te, None] == cat[tr]], axis=-1)
            learned = []
            prototypes = []
            for j in range(2):
                classifier = lr().fit(train, y[tr[idx], j] == y[tr[kdx], j])
                scores = classifier.predict_proba(test.reshape(-1, 3))[:, 1].reshape(
                    test.shape[:2]
                )
                neighbors = np.argsort(-scores, axis=1)[:, :7]
                learned.append(
                    [
                        np.bincount(y[tr[ns], j], weights=scores[i, ns] ** 2).argmax()
                        for i, ns in enumerate(neighbors)
                    ]
                )
                labels = np.unique(y[tr, j])
                centers = np.vstack(
                    [vec[tr[y[tr, j] == v]].mean(axis=0) for v in labels]
                )
                prototypes.append(labels[cosine_similarity(vec[te], centers).argmax(1)])
            put("learned_neighbors", np.stack(learned, axis=1))
            put("semantic_prototypes", np.stack(prototypes, axis=1))
        for name, parts_ in parts.items():
            save(name, seed, parts_)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument(
        "--seeds", nargs="+", default=["42", "17", "91", "family", "category"]
    )
    run(p.parse_args())
