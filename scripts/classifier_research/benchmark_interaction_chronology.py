"""Rolling validation by original task creation time. Timestamps only choose folds."""

import csv
import json
from collections import Counter
from dotenv import dotenv_values
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from .benchmark_interaction_risk import (
    DATA,
    OUT,
    ROOT,
    rows,
    groups,
    titles,
    cats,
    features,
    heads,
    y,
)
from .benchmark_interaction_luna_variants import classify, decode, local
from .report_interaction_risk import homework


def run():
    snapshot = {
        t["id"]: t["created_at"]
        for t in json.loads((DATA / "tara-factor-labels.json").read_text())["tasks"]
    }
    times = np.array([snapshot[r["task_id"]] for r in rows])
    unique = np.unique(times)
    # Half of unique creation times as warmup; four later blocks, refit on prior timestamps.
    blocks = np.array_split(unique[len(unique) // 2 :], 4)
    mask = np.array([homework(t, c) for t, c in zip(titles, cats)])
    key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    records = []
    for k, block in enumerate(blocks, 1):
        te = np.where(np.isin(times, block))[0]
        tr = np.where((times < min(block)) & ~np.isin(groups, groups[te]))[0]
        assert max(times[tr]) < min(times[te]) and set(groups[tr]).isdisjoint(
            groups[te]
        )
        a, b = features(tr, te)
        lex = local(tr, te)
        near = classify(tr, te, "nearest", key)
        rev = classify(tr, te, "reverse", key)
        preds = dict(
            luna_reverse=decode(rev),
            luna_equal_blend=decode((lex + near) / 2),
            reverse_equal_blend=decode((lex + rev) / 2),
            two_order_blend=decode(0.5 * lex + 0.25 * (near + rev)),
        )
        for name, factory in [
            ("lexical", lambda: LogisticRegression(C=4)),
            ("linear_svm", lambda: LinearSVC(C=1)),
            ("multinomial_nb", MultinomialNB),
            (
                "random_forest",
                lambda: RandomForestClassifier(n_estimators=150, random_state=42),
            ),
        ]:
            preds[name] = heads(factory, a, b, tr)
        mode = np.array([np.bincount(y[tr, j]).argmax() for j in (0, 1)])
        preds["majority"] = np.tile(mode, (len(te), 1))
        for name, p in preds.items():
            p = np.where(mask[te, None], 3, p)
            for i, v in zip(te, p):
                records.append(
                    dict(
                        method=name,
                        block=k,
                        training_tasks=len(tr),
                        task_id=rows[i]["task_id"],
                        interaction=int(v[0]),
                        risk=int(v[1]),
                        interaction_correct=int(v[0] == y[i, 0]),
                        risk_correct=int(v[1] == y[i, 1]),
                    )
                )
    with (OUT / "chronological-validation.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    for name in preds:
        subset = [r for r in records if r["method"] == name]
        assert len(set(r["task_id"] for r in subset)) == len(subset)
        print(
            name,
            len(subset),
            sum(r["interaction_correct"] + r["risk_correct"] for r in subset),
            sum(r["interaction_correct"] * r["risk_correct"] for r in subset),
        )


if __name__ == "__main__":
    run()
