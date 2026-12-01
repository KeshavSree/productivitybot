"""Select a stable hierarchical consensus from archived teacher votes and compare students."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data/labeling"
OLD = DATA / "tara-interaction-risk-consensus.csv"
ROOT = DATA / "paired-vote-benchmarks"
NEW = ROOT / "new-consensus.csv"
SEEDS = ("1049", "8111", "19031")


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_rows(path, records):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def cumulative_modes(votes, axis):
    # Explore classes from high to low so a tied count selects the higher number.
    counts = np.stack(
        [np.cumsum(votes == k, axis=axis, dtype=np.uint8) for k in (4, 3, 2, 1)]
    )
    return 4 - counts.argmax(0).astype(np.int8)


def select():
    ROOT.mkdir(exist_ok=True)
    old = csv_rows(OLD)
    votes = []
    for path in sorted((DATA / "consensus-vote-grids").glob("trial-*.npz")):
        with np.load(path) as f:
            assert f["ids"].tolist() == [r["task_id"] for r in old]
            votes.append(f["predictions"])
    votes = np.array(votes)
    assert votes.shape == (11, 10, 85, 2)
    rng = np.random.default_rng(20261128)
    reps = 1000
    totals = np.zeros((3, 10, 10))
    for _ in range(reps):
        chosen = votes[rng.permutation(11)[:10]]
        perm = np.array([rng.permutation(10) for _ in chosen])
        shuffled = chosen[np.arange(10)[:, None], perm]
        grid = cumulative_modes(cumulative_modes(shuffled, 1), 0)
        totals[0] += (grid != grid[-1, -1]).any(-1).sum(-1)
        for axis in (0, 1):
            edges = (np.diff(grid, axis=axis) != 0).any(-1).sum(-1)
            # At the cap use the final available increment (9 -> 10).
            totals[axis + 1] += np.take(edges, np.minimum(np.arange(10), 8), axis=axis)
    ref, dn, dm = totals / reps
    metrics = [
        dict(
            n=n + 1,
            m=m + 1,
            runs=(n + 1) * (m + 1),
            changes_vs_cap=ref[n, m],
            adding_trial=dn[n, m],
            adding_split=dm[n, m],
        )
        for n, m in np.ndindex(10, 10)
    ]
    write_rows(ROOT / "stability.csv", metrics)
    eligible = [
        r
        for r in metrics
        if max(r["changes_vs_cap"], r["adding_trial"], r["adding_split"]) <= 2
    ]
    best = min(eligible, key=lambda r: (r["runs"], r["changes_vs_cap"], r["n"]))
    n, m = best["n"], best["m"]
    # Use original archive order, not a permutation selected for performance.
    final = cumulative_modes(cumulative_modes(votes[:n, :m], 1)[:, -1], 0)[-1]
    labels = ("necessary_human_interaction", "risk")
    gold = np.array([[int(r[k]) for k in labels] for r in old])
    out = [
        {k: r[k] for k in ("number", "task_id", "task", "board_category")}
        | dict(zip(labels, map(int, v)))
        for r, v in zip(old, final, strict=True)
    ]
    write_rows(NEW, out)
    print(
        best,
        "changes:",
        (final != gold).sum(0),
        (final != gold).any(1).sum(),
        flush=True,
    )


def fit(which, hosted=False, blend_only=False):
    out = ROOT / which
    out.mkdir(exist_ok=True)
    os.environ.update(
        TARA_FACTOR_DATASET=str(OLD if which == "old" else NEW),
        TARA_FACTOR_RESULTS=str(out),
    )
    from . import (
        benchmark_interaction_risk as b,
        benchmark_interaction_baselines as base,
        benchmark_interaction_kernels as kernels,
        benchmark_interaction_classical as classical,
    )
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.linear_model import SGDClassifier, PassiveAggressiveClassifier
    from sklearn.neural_network import MLPClassifier
    from .benchmark_interaction_luna_variants import local, decode

    orig = csv_rows(DATA / "interaction-risk-evaluation" / "original-88.csv")
    indices = {r["task_id"]: i for i, r in enumerate(orig)}
    ix = [indices[r["task_id"]] for r in b.rows]
    assert all(
        (orig[i]["task"], orig[i]["board_category"]) == (r["task"], r["board_category"])
        for i, r in zip(ix, b.rows, strict=True)
    )
    zero = np.load(DATA / "interaction-risk-evaluation" / "luna-zero-42.npy")[ix]
    for seed in SEEDS:
        if hosted:
            from dotenv import dotenv_values
            from .benchmark_interaction_luna_variants import classify

            cache = (
                DATA / "consensus-student-evaluation" if which == "old" else out
            ) / "requests"
            token = (
                None
                if which == "old"
                else dotenv_values(b.ROOT / ".env").get("OPENAI_API_KEY")
            )
            pair_blend = []
            alone = []
            for tr, te in b.partitions(seed):
                probs = classify(tr, te, "reverse", token, cache_dir=cache)
                alone.append((te, decode(probs)))
                pair_blend.append((te, decode((probs + local(tr, te)) / 2)))
            b.save("luna_examples", seed, alone)
            b.save("reverse_equal_blend", seed, pair_blend)
            continue
        b.save(
            "luna_zero_blend",
            seed,
            [
                (te, decode((local(tr, te) + zero[te]) / 2))
                for tr, te in b.partitions(seed)
            ],
        )
        if blend_only:
            continue
        for module in (base, kernels, classical):
            module.run(seed)
        parts = {}
        for tr, te in b.partitions(seed):
            a, z = b.features(tr, te)
            for name, fn in [
                ("adaboost", lambda: AdaBoostClassifier(random_state=42)),
                (
                    "mlp",
                    lambda: MLPClassifier(
                        hidden_layer_sizes=(32,), max_iter=400, random_state=42
                    ),
                ),
                ("sgd_log", lambda: SGDClassifier(loss="log_loss", random_state=42)),
                (
                    "passive_aggressive",
                    lambda: PassiveAggressiveClassifier(random_state=42),
                ),
            ]:
                parts.setdefault(name, []).append((te, b.heads(fn, a, z, tr)))
        for name, records in parts.items():
            b.save(name, seed, records)


def semantic(which):
    out = ROOT / which
    os.environ.update(
        TARA_FACTOR_DATASET=str(OLD if which == "old" else NEW),
        TARA_FACTOR_RESULTS=str(out),
    )
    from . import benchmark_interaction_risk as b
    from .report_interaction_risk import homework
    from sklearn.linear_model import LogisticRegression
    from catboost import CatBoostClassifier

    hw = np.array([homework(t, c) for t, c in zip(b.titles, b.cats)])
    with np.load(DATA / "research-minilm-vectors.npz") as v:
        mapping = dict(zip(v["ids"].tolist(), v["full"]))
    x = np.zeros((len(hw), len(next(iter(mapping.values())))))
    for i in np.flatnonzero(~hw):
        x[i] = mapping[b.rows[i]["task_id"]]
    constructors = {
        "minilm_logistic": lambda: LogisticRegression(C=5, max_iter=800),
        "minilm_catboost": lambda: CatBoostClassifier(
            iterations=100,
            depth=3,
            verbose=False,
            allow_writing_files=False,
            thread_count=2,
            random_seed=42,
        ),
    }
    for seed in SEEDS:
        for method, fn in constructors.items():
            parts = []
            for tr, te in b.partitions(seed):
                train = tr[~hw[tr]]
                test = te[~hw[te]]
                pred = np.full((len(te), 2), 3)
                if len(test):
                    pred[~hw[te]] = b.heads(fn, x[train], x[test], train)
                parts.append((te, pred))
            b.save(method, seed, parts)


def report():
    from .report_interaction_risk import homework
    from .benchmark_interaction_risk import partitions
    from sklearn.model_selection import GroupKFold
    import re

    refs = [csv_rows(OLD), csv_rows(NEW)]
    ids = [r["task_id"] for r in refs[0]]
    assert len(set(ids)) == 85 and [r["task_id"] for r in refs[1]] == ids
    hw = np.array([homework(r["task"], r["board_category"]) for r in refs[0]])
    assert hw.sum() == 9
    scores = {}
    detail = []
    # Recreate fold membership from the common input titles for reproducibility.
    groups = [re.sub(r"[\W_]+", " ", r["task"].casefold()).strip() for r in refs[0]]
    assignments = {}
    for seed in SEEDS:
        assignments[seed] = [
            [ids[i] for i in te]
            for _, te in GroupKFold(5, shuffle=True, random_state=int(seed)).split(
                ids, groups=groups
            )
        ]
    (ROOT / "validation-folds.json").write_text(json.dumps(assignments, indent=2))
    for tag, rs in zip(("old", "new"), refs, strict=True):
        gold = np.array(
            [[int(r[k]) for k in ("necessary_human_interaction", "risk")] for r in rs]
        )
        assert np.all(gold[hw] == 3)
        for f in (ROOT / tag).glob("*_*.json"):
            method, seed = f.stem.rsplit("_", 1)
            if seed not in SEEDS:
                continue
            obj = json.loads(f.read_text())
            assert obj["ids"] == ids
            pred = np.array(obj["predictions"])
            assert pred.shape == gold.shape
            pred[hw] = 3
            hits = int((pred == gold).all(1).sum())
            detail.append(
                dict(
                    method=method, benchmark=tag, seed=seed, both_correct=hits, tasks=85
                )
            )
            scores.setdefault(method, {}).setdefault(tag, []).append(hits)
    write_rows(
        ROOT / "per-split-counts.csv",
        sorted(detail, key=lambda r: (r["method"], r["benchmark"], r["seed"])),
    )
    table = [
        {
            "method": name,
            **{
                f"{side}_BRM": round(sum(data[side]) / 255 * 100, 1)
                for side in ("old", "new")
            },
        }
        for name, data in sorted(scores.items())
        if all(len(data.get(k, [])) == 3 for k in ("old", "new"))
    ]
    write_rows(ROOT / "paired-BRM.csv", table)
    for row in table:
        print(*row.values())


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "select":
        select()
    elif sys.argv[1] == "report":
        report()
    elif "--semantic" in sys.argv:
        semantic(sys.argv[1])
    else:
        fit(sys.argv[1], "--hosted" in sys.argv, "--blend-only" in sys.argv)
