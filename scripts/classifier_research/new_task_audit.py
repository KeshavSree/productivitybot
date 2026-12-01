"""Independently audit per-task costs and paired differences on fresh pseudo-arrivals."""

import json
from collections import Counter

import numpy as np

from .new_task_bank import OUT, ref
from .new_task_prospective import CASES, CASE_SEEDS, DEST
from .new_task_voting import GOLD
from .paired_vote_benchmarks import csv_rows, write_rows


def high_tie_mode(labels):
    counts = Counter(labels)
    return max(counts, key=lambda label: (counts[label], label))


def main():
    records = [r for name in ("results", "certified-results", "full-results")
               for r in csv_rows(DEST / f"{name}.csv")]
    names = list(dict.fromkeys(r["method"] for r in records))
    keys = {(int(r["run"]), r["task_id"], r["method"]): r for r in records}
    assert len(keys) == len(records) == len(CASE_SEEDS) * len(ref.IDS) * len(names)
    rng = np.random.default_rng(187077)
    sample = rng.integers(0, len(ref.IDS), (5000, len(ref.IDS)))
    result = []
    base = None
    for name in ["full"] + [n for n in names if n != "full"]:
        grid = [[keys[rep, task, name] for task in ref.IDS] for rep in range(len(CASE_SEEDS))]
        pred = np.array([[[int(r[k]) for k in ("interaction", "risk")] for r in rows] for rows in grid])
        calls = np.array([[int(r["calls"]) for r in rows] for rows in grid])
        tokens = np.array([[int(r["tokens"]) for r in rows] for rows in grid])
        assert (pred[:, ref.HW] == 3).all() and not calls[:, ref.HW].any() and not tokens[:, ref.HW].any()
        hit = (pred == GOLD).all(-1)
        if base is None:
            base = pred.copy()
        same = (base == pred).all(-1)
        delta = hit.mean(0) - (base == GOLD).all(-1).mean(0)
        lo, hi = np.percentile(100 * delta[sample].mean(1), [2.5, 97.5])
        repeats = (pred[0] == pred[1]).all(-1)
        if name in ("full", "exact", "exact-anchor", "short-light", "short-medium", "short-heavy"):
            assert same.all()
        result.append(dict(method=name, graded=len(hit.ravel()), benchmark_matches=int(hit.sum()),
                           repeats_compared=len(repeats), repeat_matches=int(repeats.sum()),
                           original_method_matches=int(same.sum()), unique_tasks_changed=int((~same).any(0).sum()),
                           under_risk=int((pred[...,1] < GOLD[...,1]).sum()),
                           calls=calls.mean(), calls_non_homework=calls[:,~ref.HW].mean(),
                           calls_p95=np.percentile(calls,95), input_tokens=tokens.mean(),
                           usd_per_1000=tokens.mean()/10000, brm_delta_ci_low=lo, brm_delta_ci_high=hi))

    from .new_task_bank import payload
    import hashlib
    for rep, i in CASES:
        folder = DEST / f"r{rep}" / str(i)
        with np.load(folder / "plan.npz") as f:
            assert f["seed"].item() == CASE_SEEDS[rep] and i not in f["demos"] and len(f["demos"]) == 70
            cache = {}
            votes = []
            for local, examples in zip(f["local"], f["demos"], strict=True):
                key = hashlib.sha256(payload(i, examples)).hexdigest()
                if key not in cache:
                    cache[key] = json.loads((folder / f"{key}.json").read_text())
                score = local + cache[key]["prob"]
                votes.append((score[:4].argmax()+1, score[4:].argmax()+1))
        full_row = keys[rep, ref.IDS[i], "full"]
        assert int(full_row["calls"]) == len(cache)
        assert int(full_row["tokens"]) == sum(item["tokens"] for item in cache.values())
        for head, field in enumerate(("interaction", "risk")):
            inner = [high_tie_mode(v[head] for v in votes[t:t+10]) for t in range(0,70,10)]
            assert high_tie_mode(inner) == int(full_row[field])
    write_rows(OUT / "new-arrival-comparison.csv", result)
    print("Full online prompt sets, reported usage, target exclusion and both nested modes verified.")


if __name__ == "__main__":
    main()
