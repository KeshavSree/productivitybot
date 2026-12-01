"""Check cheap text baselines on later-created tasks and time local batch inference."""

import csv
import json
import time
import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from .consensus_students import DATA, bench
from .report_interaction_risk import homework


def main():
    times = {
        t["id"]: t["created_at"]
        for t in json.loads((DATA / "tara-factor-labels.json").read_text())["tasks"]
    }
    t = np.array([times[r["task_id"]] for r in bench.rows])
    u = np.unique(t)
    records = []
    for idx, chunk in enumerate(np.array_split(u[len(u) // 2 :], 4)):
        te = np.where(np.isin(t, chunk))[0]
        tr = np.where((t < min(chunk)) & ~np.isin(bench.groups, bench.groups[te]))[0]
        assert max(t[tr]) < min(t[te])
        a, b = bench.features(tr, te)
        h = np.array([homework(bench.titles[i], bench.cats[i]) for i in te])
        for name, factory in [
            ("linear_svm", lambda: LinearSVC(C=1)),
            ("ridge", RidgeClassifier),
            ("complement_nb", ComplementNB),
            ("lexical", lambda: LogisticRegression(C=4, max_iter=500)),
        ]:
            p = bench.heads(factory, a, b, tr)
            p[h] = 3
            for i, v in zip(te, p):
                records.append(
                    dict(
                        method=name,
                        block=idx + 1,
                        id=bench.rows[i]["task_id"],
                        interaction=int(v[0]),
                        risk=int(v[1]),
                        interaction_correct=int(v[0] == bench.y[i, 0]),
                        risk_correct=int(v[1] == bench.y[i, 1]),
                    )
                )
    with (bench.OUT / "chronology.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for name in sorted(set(r["method"] for r in records)):
        rs = [r for r in records if r["method"] == name]
        print(
            name,
            len(rs),
            sum(r["interaction_correct"] + r["risk_correct"] for r in rs),
            sum(r["interaction_correct"] * r["risk_correct"] for r in rs),
        )


if __name__ == "__main__":
    main()
