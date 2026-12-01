"""Generate a consensus from four independently shuffled out-of-fold runs."""

import csv
import os
from pathlib import Path

os.environ["TARA_FACTOR_DATASET"] = str(
    Path(__file__).resolve().parents[2]
    / "data/labeling/tara-interaction-risk-proposed.csv"
)
from collections import Counter
from dotenv import dotenv_values
import numpy as np
from .benchmark_interaction_risk import DATA, ROOT, partitions, rows
from .benchmark_interaction_luna_variants import classify, local, decode
from .report_interaction_risk import homework


def mode(values):
    counts = Counter(values)
    tied = [k for k, v in counts.items() if v == max(counts.values())]
    return max(tied), len(tied) > 1


def main():
    assert all(r["task"].strip().casefold() not in ("", "sto") for r in rows)
    key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    runs = []
    seeds = ("42", "17", "91", "731")
    for seed in seeds:
        predictions = np.zeros((len(rows), 2), dtype=int)
        folds = np.zeros(len(rows), dtype=int)
        for fold, (tr, te) in enumerate(partitions(seed), 1):
            assert not folds[te].any()
            predictions[te] = decode(
                (classify(tr, te, "reverse", key) + local(tr, te)) / 2
            )
            folds[te] = fold
        assert folds.all()
        for i, r in enumerate(rows):
            if homework(r["task"], r["board_category"]):
                predictions[i] = [3, 3]
        assert np.all((predictions >= 1) & (predictions <= [4, 3]))
        runs.append((predictions, folds))
        print("Completed", seed, flush=True)
    output = []
    for i, r in enumerate(rows):
        votes = [tuple(map(int, p[i])) for p, f in runs]
        inter, it = mode([a for a, b in votes])
        risk, rt = mode([b for a, b in votes])
        row = dict(
            number=r["number"],
            task_id=r["task_id"],
            task=r["task"],
            board_category=r["board_category"],
            necessary_human_interaction=inter,
            risk=risk,
            interaction_tie=it,
            risk_tie=rt,
        )
        for seed, (p, f), (a, b) in zip(seeds, runs, votes, strict=True):
            row.update(
                {f"interaction_{seed}": a, f"risk_{seed}": b, f"fold_{seed}": int(f[i])}
            )
        output.append(row)
    with (DATA / "tara-interaction-risk-consensus.csv").open("w") as out:
        writer = csv.DictWriter(out, output[0])
        writer.writeheader()
        writer.writerows(output)
    print(
        "Frequency",
        Counter((r["necessary_human_interaction"], r["risk"]) for r in output),
    )


if __name__ == "__main__":
    main()
