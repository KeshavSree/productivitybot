"""Score all complete methods on three common validation assignments."""

import csv
import json
from collections import Counter, defaultdict
import numpy as np
from .consensus_students import DATA, SEEDS, bench
from .report_interaction_risk import homework


def cached_zero_shot():
    old = DATA / "interaction-risk-evaluation"
    old_rows = list(csv.DictReader((old / "original-88.csv").open()))
    lookup = {r["task_id"]: i for i, r in enumerate(old_rows)}
    ix = [lookup[r["task_id"]] for r in bench.rows]
    for i, r in zip(ix, bench.rows):
        assert all(old_rows[i][k] == r[k] for k in ("task", "board_category"))
    for recipe in ("luna_zero", "luna_full_rubric_zero"):
        record = json.loads((old / f"{recipe}_42.json").read_text())
        assert record["ids"] == [r["task_id"] for r in old_rows]
        preds = np.array(record["predictions"])[ix]
        for seed in SEEDS:
            bench.save(
                "cached_" + recipe,
                seed,
                [(te, preds[te]) for _, te in bench.partitions(seed)],
            )


def runtime(name):
    if name.startswith("cascade_"):
        budget = name.split("_")[1]
        with (bench.OUT / "routing.csv").open() as f:
            rs = [r for r in csv.DictReader(f) if r["budget"] == budget]
        rate = sum(int(r["routed"]) for r in rs) / sum(int(r["tasks"]) for r in rs)
        return f"{rate:.2f} Luna calls/task"
    if name.startswith("luna_bag3_"):
        return "3 Luna calls"
    if name.startswith("cached_luna_"):
        return "1 Luna call, no demonstrations"
    if name.startswith("cached_") or name in (
        "physical_guard",
        "risk_threshold",
        "risk_recall",
        "specialists",
        "uniform_blend",
        "hard_vote",
        "predicate_rules",
    ):
        return "1 Luna predicate request (16 fields)"
    if name.startswith("local_qwen"):
        return "Local Qwen"
    if name.startswith("luna_") or name in (
        "two_order_blend",
        "reverse_equal_blend",
        "nested_factor_blend",
        "nested_prior_calibration",
    ):
        if name in (
            "two_order_blend",
            "luna_null_calibrated",
            "luna_bag_average",
            "luna_bag_blend",
        ):
            return "2 Luna calls"
        return "1 Luna call"
    if name.startswith(("signal_", "stack_", "zero_nli")):
        return "Local DeBERTa"
    if name.startswith(("gte_", "learned_neighbors", "semantic_prototypes")):
        return "Local GTE"
    if name.startswith(("minilm", "semantic_knn", "catboost")):
        return "Local MiniLM"
    return "Local text model"


def score():
    ids = [r["task_id"] for r in bench.rows]
    assert len(set(ids)) == len(ids) == 85
    mask = np.array([homework(t, c) for t, c in zip(bench.titles, bench.cats)])
    assert mask.sum() == 9
    scores = []
    by_name = defaultdict(list)
    for seed in SEEDS:
        splits = list(bench.partitions(seed))
        assert sorted(i for _, te in splits for i in te) == list(range(85))
        for path in sorted(bench.OUT.glob(f"*_{seed}.json")):
            name = path.stem.rsplit("_", 1)[0]
            if name.endswith("_hw"):
                continue
            data = json.loads(path.read_text())
            assert data["ids"] == ids
            p = np.array(data["predictions"])
            assert p.shape == (85, 2) and np.all((p >= 0) & (p <= [4, 3]))
            p[mask] = 3
            ok = p == bench.y
            high = bench.y[:, 1] == 3
            physical = bench.y[:, 0] == 4
            result = dict(
                method=name,
                inference=runtime(name),
                seed=seed,
                interaction_correct=int(ok[:, 0].sum()),
                risk_correct=int(ok[:, 1].sum()),
                correct=int(ok.sum()),
                exact=int(ok.all(1).sum()),
                nonhomework_correct=int(ok[~mask].sum()),
                high_risk_hits=int(ok[high, 1].sum()),
                high_risk_flags=int((p[:, 1] == 3).sum()),
                physical_hits=int(ok[physical, 0].sum()),
            )
            scores.append(result)
            by_name[name].append(result)
    with (bench.OUT / "splits.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=scores[0])
        w.writeheader()
        w.writerows(scores)
    summary = []
    for name, rs in by_name.items():
        if len(rs) != len(SEEDS):
            continue
        row = dict(method=name, inference=runtime(name))
        for k, den in [
            ("correct", 170),
            ("interaction_correct", 85),
            ("risk_correct", 85),
            ("exact", 85),
            ("nonhomework_correct", 152),
            ("high_risk_hits", 26),
            ("physical_hits", 2),
        ]:
            if k == "high_risk_hits":
                den = int((bench.y[:, 1] == 3).sum())
            row[k] = round(sum(r[k] for r in rs) / (den * len(rs)) * 100, 2)
        summary.append(row)
    summary.sort(key=lambda r: (-r["correct"], -r["exact"], r["method"]))
    with (bench.OUT / "leaderboard.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)
    print(len(summary), "complete variants")
    for r in summary[:12]:
        print(r["method"], r["correct"], r["exact"], r["inference"])


if __name__ == "__main__":
    cached_zero_shot()
    score()
