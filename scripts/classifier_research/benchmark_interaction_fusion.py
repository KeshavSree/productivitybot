"""Offline probability fusion and specialist weights using cached nested Luna folds."""

import argparse
import numpy as np
from sklearn.model_selection import GroupKFold
from .benchmark_interaction_risk import OUT, groups, partitions, save, y
from .benchmark_interaction_luna_variants import classify, decode, local


def normalize(a):
    return a / np.maximum(a.sum(axis=1, keepdims=True), 1e-10)


def run(seed, inner_available):
    best = {}
    for tr, te in partitions(seed):
        luna = classify(tr, te, "nearest", None)
        lex = local(tr, te)

        def add(name, p):
            best.setdefault(name, []).append((te, decode(p)))

        reverse_cache = OUT / f"luna-reverse-{seed}.npy"
        if reverse_cache.exists():
            r = np.load(reverse_cache)[te]
            add("reverse_equal_blend", (r + lex) / 2)
            add("two_order_blend", 0.5 * lex + 0.25 * (luna + r))
        if inner_available:
            a = np.zeros((len(tr), 7))
            b = a.copy()
            for fit, val in GroupKFold(4).split(tr, groups=groups[tr]):
                a[val] = classify(tr[fit], tr[val], "nearest", None)
                b[val] = local(tr[fit], tr[val])
            p = np.zeros_like(luna)
            corrected = p.copy()
            for j, (s, e) in enumerate(((0, 4), (4, 7))):
                weights = np.arange(0, 1.01, 0.125)
                target = y[tr, j] - 1

                def loss(w):
                    vals = normalize(w * a[:, s:e] + (1 - w) * b[:, s:e])
                    return -np.log(
                        np.maximum(vals[np.arange(len(tr)), target], 1e-8)
                    ).mean()

                w = min(weights, key=loss)
                p[:, s:e] = normalize(w * luna[:, s:e] + (1 - w) * lex[:, s:e])
                inside = normalize(w * a[:, s:e] + (1 - w) * b[:, s:e])
                expected = inside.sum(0)
                actual = np.bincount(target, minlength=e - s)
                corrected[:, s:e] = p[:, s:e] * ((actual + 1) / (expected + 1)) ** 0.5
            add("nested_factor_blend", p)
            add("nested_prior_calibration", corrected)
        else:
            add("confirmation_equal_luna", (luna + lex) / 2)
    for name, parts in best.items():
        save(name, seed, parts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--seeds", nargs="+", default=["42", "17", "91", "family", "category"]
    )
    a = p.parse_args()
    for seed in a.seeds:
        run(seed, True)
