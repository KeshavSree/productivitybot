"""Replay vote budgets and stopping rules with the previously frozen task benchmark."""

import itertools
from pathlib import Path

import numpy as np

from .new_task_bank import OUT, SOURCES, ref
from .paired_vote_benchmarks import csv_rows, write_rows

GOLD = np.array([[int(r[k]) for k in ("necessary_human_interaction", "risk")]
                 for r in csv_rows(ref.NEW)])


def mode(votes, axis):
    return 4 - np.stack([(votes == k).sum(axis=axis) for k in (4, 3, 2, 1)]).argmax(0)


def full(votes):
    return mode(mode(votes, 2), 1)


def steps(votes, axis, rule):
    """Number of observations required per head. Each successive prefix shares its suffix budget."""
    length = votes.shape[axis]
    positions = np.arange(1, length + 1).reshape(
        tuple(length if i == axis else 1 for i in range(votes.ndim)))
    outputs = []
    lengths = []
    for head, classes in enumerate((4, 3)):
        x = votes[..., head:head+1]
        counts = np.stack([np.cumsum(x == k, axis=axis) for k in range(1, classes+1)], axis=-1)
        # A one-count difference outweighs the class priority; higher class wins a tied count.
        ranked = np.sort(counts * 5 + np.arange(1, classes+1), axis=-1)
        gap = ranked[..., -1] - ranked[..., -2]
        locked = gap > 5 * (length - positions)
        if rule != "exact":
            minimum, fraction = rule
            locked |= (positions >= minimum) & (counts.max(-1) >= fraction * positions)
        assert np.all(np.take(locked, -1, axis=axis))
        end = locked.argmax(axis=axis)
        winner = np.take_along_axis(
            (counts * 5 + np.arange(1, classes+1)).argmax(-1) + 1,
            np.expand_dims(end, axis), axis=axis).squeeze(axis)
        outputs.append(winner)
        lengths.append(end + 1)
    return np.concatenate(outputs, axis=-1), np.concatenate(lengths, axis=-1)


def stop(votes, inner_rule="exact", outer_rule="exact"):
    winners, inner_end = steps(votes, 2, inner_rule)
    pred, outer_end = steps(winners, 1, outer_rule)
    used = np.where(np.arange(votes.shape[1])[None, :, None, None] < outer_end[:, None],
                    inner_end, 0).max(-1)
    mask = np.arange(votes.shape[2])[None, None, :, None] < used[:, :, None]
    mask[..., ref.HW] = False
    return pred, mask


def summarize(pred, calls, full_labels=None):
    hits = (pred == GOLD).all(-1)
    r = len(pred)
    task_count = len(GOLD)
    pairs = np.tril_indices(r, -1)
    rates = (pred[:, None] == pred[None, :]).all(-1)[pairs].mean(axis=0)
    values = dict(repeats=r, task_count=task_count, benchmark_pct=100*hits.mean(),
                  repeat_pct=100*rates.mean(), calls_per_task=float(calls.mean()),
                  calls_p95=float(np.percentile(calls, 95)),
                  non_hw_benchmark_pct=100*hits[:, ~ref.HW].mean(),
                  under_risk_pct=100*(pred[..., 1] < GOLD[:, 1]).mean())
    if full_labels is not None:
        values["full_match_pct"] = 100*(pred == full_labels).all(-1).mean()
    return values


def archive_votes():
    return np.array([[ref.read_split(271111 + r*70 + j, folder) for j in range(70)]
                     for r, folder in enumerate(SOURCES)]).reshape(19, 7, 10, 85, 2)


def budget_grid(raw):
    results = []
    for name, data in [("development", raw[:9]), ("verification", raw[9:])]:
        sequence = data.reshape(-1, 85, 2)
        blocks = sequence[:len(sequence)//100*100].reshape(-1, 10, 10, 85, 2)
        for n, m in itertools.product(range(1, 11), repeat=2):
            v = blocks[:, :n, :m]
            pred, mask = stop(v)
            target = full(v)
            np.testing.assert_array_equal(pred, target)
            calls = np.broadcast_to((~ref.HW) * (n*m), target.shape[:2])
            for method, p, c in [("two-stage", target, calls), ("exact-stop", pred, mask.sum((1, 2))),
                                 ("flat", mode(v.reshape(-1, n*m, 85, 2), 1), calls)]:
                results.append(dict(batch=name, trials=n, votes=m, method=method, **summarize(p,c)))
    write_rows(OUT / "budget-grid.csv", results)


def main():
    raw = archive_votes()
    budget_grid(raw)
    results = []
    for name, data in [("development", raw[:9]), ("verification", raw[9:])]:
        baseline = full(data)
        for inner, outer in itertools.product(
                ["exact", (2,1), (3,1), (4,1), (3,.8), (5,.8), (4,.75)],
                ["exact", (2,1), (3,1), (4,1), (3,.8)]):
            pred, mask = stop(data, inner, outer)
            if inner == outer == "exact":
                np.testing.assert_array_equal(pred, baseline)
            results.append(dict(batch=name, inner=str(inner), outer=str(outer),
                                **summarize(pred, mask.sum((1,2)), baseline)))
    write_rows(OUT / "stopping-grid.csv", results)
    for r in results:
        if r["inner"] == r["outer"] == "exact":
            print(r, flush=True)


if __name__ == "__main__":
    main()
