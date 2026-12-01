"""Run ten independent held-out new-task classifications with the aggressive stop rule."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
from itertools import combinations

import numpy as np

from .new_task_prospective import CASE_SEEDS, DEST, METHODS, evaluate, prepare, ref
from .new_task_voting import GOLD
from .paired_vote_benchmarks import write_rows


DIRECTORY = DEST.parent / "aggressive-ten-runs"
SEEDS = tuple(map(int, np.random.SeedSequence([20261129, 73341]).generate_state(10)))
METHOD = "lower-cost"
CASES = [(r, int(i)) for r in range(10) for i in np.flatnonzero(~ref.HW)]


def evaluate_ready(case):
    r, i = case
    plan = DIRECTORY / f"r{r}" / str(i) / "plan.npz"
    deadline = time.monotonic() + 180
    while not plan.is_file():
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Preparation has not reached run {r+1}, task index {i}")
        time.sleep(.5)
    return evaluate(case, destination=DIRECTORY, seeds=SEEDS, methods=(METHOD,))


def classify_runs(stage):
    assert METHODS[METHOD] == (2, .75, .12, 12)
    assert len(set(SEEDS)) == 10 and set(SEEDS).isdisjoint(CASE_SEEDS)
    if stage == "prepare":
        pool = ProcessPoolExecutor(max_workers=6)
        job = partial(prepare, destination=DIRECTORY, seeds=SEEDS)
    else:
        pool = ThreadPoolExecutor(max_workers=16)
        job = evaluate_ready
    with pool:
        futures = [pool.submit(job, case) for case in CASES]
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            if n % 76 == 0:
                print(f"{stage} {n}/{len(CASES)} non-homework cases", flush=True)


def report():
    rows = []
    labels = np.zeros((10, len(ref.IDS), 2), dtype=int)
    history_plans = {int(i): set() for i in np.flatnonzero(~ref.HW)}
    assert len(set(ref.IDS)) == 85 and ref.HW.sum() == 9
    for r, seed in enumerate(SEEDS):
        for i, task in enumerate(ref.IDS):
            if ref.HW[i]:
                row = dict(run=r, task_id=task, method=METHOD, interaction=3, risk=3,
                           early=False, calls=0, tokens=0)
            else:
                folder = DIRECTORY / f"r{r}" / str(i)
                with np.load(folder / "plan.npz") as sample:
                    assert sample["seed"].item() == seed and sample["input_hash"].item() == ref.INPUT_HASH
                    demos = sample["demos"]
                    assert demos.shape == (70,12) and i not in demos
                    history_plans[i].add(hashlib.sha256(demos.tobytes()).digest())
                [row] = json.loads((folder / "result.json").read_text())
                assert (row["task_id"], row["run"], row["method"]) == (task, r, METHOD)
                assert 1 <= row["calls"] <= 70 and row["tokens"] > 0
            labels[r, i] = [row["interaction"], row["risk"]]
            rows.append({**row, "run": r + 1})
    assert all(len(plans) == 10 for plans in history_plans.values())
    assert ((labels >= 1) & (labels <= [4,3])).all()
    mismatch = (labels[:, None] != labels[None, :]).any(axis=-1).sum(axis=-1)
    np.testing.assert_array_equal(mismatch, mismatch.T)
    assert not mismatch.diagonal().any()
    pairs = np.array([mismatch[b,a] for a,b in combinations(range(10), 2)])
    # Count the same disagreements by task and rating frequency, independently of the matrix.
    totals = [Counter(map(tuple, labels[:,i])) for i in range(85)]
    assert pairs.sum() == sum(45 - sum(n*(n-1)//2 for n in counts.values()) for counts in totals)
    write_rows(DIRECTORY / "predictions.csv", rows)
    with (DIRECTORY / "lower-triangle.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["run", *range(1,11)])
        for r, counts in enumerate(mismatch):
            writer.writerow([r+1, *[counts[j] if j < r else "" for j in range(10)]])
    stats = dict(seeds=SEEDS, method=METHODS[METHOD], tasks=85, classifications=len(rows), pairs=len(pairs),
                 total_disagreements=int(pairs.sum()), min_disagreements=int(pairs.min()),
                 max_disagreements=int(pairs.max()), mean_disagreements=float(pairs.mean()),
                 agreement_pct=float(100*(1-pairs.mean()/85)), stable_tasks=sum(len(c)==1 for c in totals),
                 calls=sum(x["calls"] for x in rows), early=sum(x["early"] for x in rows),
                 input_tokens=sum(x["tokens"] for x in rows), frozen_matches=int((labels==GOLD).all(-1).sum()))
    (DIRECTORY / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "report"))
    stage = parser.parse_args().action
    if stage == "report":
        report()
    else:
        classify_runs(stage)
