"""Spend one Luna call only on tasks with low linear-SVM decision margins."""

import csv
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from .consensus_students import bench, SEEDS
from .report_interaction_risk import homework
from .benchmark_interaction_luna_variants import local, decode


def cheap(tr, te):
    a, b = bench.features(tr, te)
    ratings = []
    gaps = []
    for j in (0, 1):
        model = LinearSVC(C=1).fit(a, bench.y[tr, j])
        ratings.append(model.predict(b))
        s = model.decision_function(b)
        if s.ndim == 1:
            s = np.stack([-s, s], axis=1)
        ordered = np.sort(s, axis=1)
        gaps.append(ordered[:, -1] - ordered[:, -2])
    return np.stack(ratings, axis=1), np.min(gaps, axis=0)


def run():
    records = []
    h = np.array([homework(t, c) for t, c in zip(bench.titles, bench.cats)])
    for seed in SEEDS:
        probs = np.load(bench.OUT / f"luna-reverse-{seed}.npy")
        parts = {b: [] for b in (25, 50, 75)}
        for fold, (tr, te) in enumerate(bench.partitions(seed), 1):
            inner = np.zeros(len(tr))
            for fit, val in GroupKFold(4).split(tr, groups=bench.groups[tr]):
                inner[val] = cheap(tr[fit], tr[val])[1]
            pred, margin = cheap(tr, te)
            stronger = decode((local(tr, te) + probs[te]) / 2)
            for budget in parts:
                threshold = np.percentile(inner[~h[tr]], budget)
                use = (margin <= threshold) & ~h[te]
                p = np.where(use[:, None], stronger, pred)
                p[h[te]] = 3
                parts[budget].append((te, p))
                records.append(
                    dict(
                        seed=seed,
                        fold=fold,
                        budget=budget,
                        eligible=int((~h[te]).sum()),
                        tasks=len(te),
                        routed=int(use.sum()),
                    )
                )
        for b, items in parts.items():
            bench.save(f"cascade_{b}", seed, items)
    with (bench.OUT / "routing.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def chronological():
    # Validate the routing policy with the same stronger predictions as the hosted chronological run.
    rs = list(csv.DictReader((bench.OUT / "chronological-validation.csv").open()))
    teacher = {r["task_id"]: r for r in rs if r["method"] == "reverse_equal_blend"}
    times = {
        r["id"]: r["created_at"]
        for r in json.loads((bench.DATA / "tara-factor-labels.json").read_text())[
            "tasks"
        ]
    }
    t = np.array([times[r["task_id"]] for r in bench.rows])
    h = np.array([homework(t, c) for t, c in zip(bench.titles, bench.cats)])
    records = []
    for k in range(1, 5):
        te = np.array(
            [
                i
                for i, r in enumerate(bench.rows)
                if r["task_id"] in teacher and int(teacher[r["task_id"]]["block"]) == k
            ]
        )
        tr = np.where((t < min(t[te])) & ~np.isin(bench.groups, bench.groups[te]))[0]
        inner = np.zeros(len(tr))
        for fit, val in GroupKFold(4).split(tr, groups=bench.groups[tr]):
            inner[val] = cheap(tr[fit], tr[val])[1]
        pred, margin = cheap(tr, te)
        stronger = np.array(
            [
                [
                    int(teacher[bench.rows[i]["task_id"]][n])
                    for n in ("interaction", "risk")
                ]
                for i in te
            ]
        )
        for b in (25, 50, 75):
            route = (margin <= np.percentile(inner[~h[tr]], b)) & ~h[te]
            p = np.where(route[:, None], stronger, pred)
            p[h[te]] = 3
            for j, i in enumerate(te):
                records.append(
                    dict(
                        method=f"cascade_{b}",
                        block=k,
                        id=bench.rows[i]["task_id"],
                        routed=int(route[j]),
                        interaction_correct=int(p[j, 0] == bench.y[i, 0]),
                        risk_correct=int(p[j, 1] == bench.y[i, 1]),
                    )
                )
    with (bench.OUT / "chronological-routing.csv").open("w") as out:
        writer = csv.DictWriter(out, records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    run()
    chronological()
