"""Check whether a majority of independent, cheap classifications buys consistency."""

from itertools import combinations

import numpy as np

from .new_task_bank import OUT, ref
from .new_task_voting import GOLD, mode
from .paired_vote_benchmarks import write_rows


def run():
    policies = {
        "archive-policies.npz": ["direct/coverage/3", "proxy/coverage/1/mean", "stop/local-first/exact/exact"],
        "cascade-policies.npz": [f"pilot/coverage/{k}/0.75/{gap}/{cap}" for k, gap, cap in (
            (1, 0, 5), (1, .12, 5), (2, 0, 5), (2, .12, 12), (3, .12, 12), (3, .2, 5))],
    }
    rows = []
    for file, methods in policies.items():
        with np.load(OUT / file) as saved:
            assert saved["ids"].tolist() == ref.IDS
            names = saved["names"].tolist()
            all_predictions, all_costs = saved["pred"], saved["calls"]
        for method in methods:
            ix = names.index(method)
            for name, batch in [("development", slice(0, 9)), ("verification", slice(9, None))]:
                pred, cost = all_predictions[ix, batch], all_costs[ix, batch]
                for k in range(1, len(pred) // 2 + 1):
                    subsets = np.array(list(combinations(range(len(pred)), k)))
                    bits = (1 << subsets).sum(1)
                    lhs, rhs = np.where(np.tril((bits[:, None] & bits[None]) == 0, -1))
                    decision = mode(pred[subsets], axis=1)
                    rows.append(dict(method=method, batch=name, independent_pilots=k,
                                     disjoint_pairs=len(lhs),
                                     benchmark_pct=100 * (decision == GOLD).all(-1).mean(),
                                     repeat_pct=100 * (decision[lhs] == decision[rhs]).all(-1).mean(),
                                     calls_before_cross_pilot_reuse=k * cost.mean()))
    write_rows(OUT / "repeated-pilots.csv", rows)


if __name__ == "__main__":
    run()
