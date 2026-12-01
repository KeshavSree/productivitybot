"""Replay label-free Luna probabilities and fit the cheap lexical head to consensus labels."""

import csv
import numpy as np
from .consensus_students import DATA, SEEDS, bench
from .benchmark_interaction_luna_variants import local, decode


def run():
    old = DATA / "interaction-risk-evaluation"
    orig = list(csv.DictReader((old / "original-88.csv").open()))
    mapping = {r["task_id"]: i for i, r in enumerate(orig)}
    indices = [mapping[r["task_id"]] for r in bench.rows]
    assert all(
        (orig[i]["task"], orig[i]["board_category"]) == (r["task"], r["board_category"])
        for i, r in zip(indices, bench.rows, strict=True)
    )
    zero = np.load(old / "luna-zero-42.npy")[indices]
    assert zero.shape == (85, 7)
    for seed in SEEDS:
        parts = []
        for tr, te in bench.partitions(seed):
            parts.append((te, decode((local(tr, te) + zero[te]) / 2)))
        bench.save("luna_zero_equal_blend", seed, parts)


if __name__ == "__main__":
    run()
