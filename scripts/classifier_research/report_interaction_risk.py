"""Score private out-of-fold predictions under identical homework handling."""

import csv
import json
from tara.rating_model import homework
import numpy as np
from .benchmark_interaction_risk import (
    DATA,
    OUT,
    cats,
    groups,
    partitions,
    rows,
    titles,
    y,
)
from sklearn.metrics import f1_score


def main():
    hw = np.array([homework(t, c) for t, c in zip(titles, cats)])
    ids = [r["task_id"] for r in rows]
    orig = json.loads((DATA / "tara-factor-labels.json").read_text())
    assert set(np.array(ids)[hw]) == {
        i for i, a in orig["answers"].items() if a.get("override") == "Homework"
    }
    scores = []
    splits = {}
    for seed in ["42", "17", "91", "family", "category", "731", "2029", "3991"]:
        splits[seed] = [[ids[i] for i in te] for _, te in partitions(seed)]
        files = sorted(OUT.glob(f"*_{seed}.json"))
        for path in files:
            name = path.stem.rsplit("_", 1)[0]
            if name.endswith("_hw"):
                continue
            result = json.loads(path.read_text())
            assert result["ids"] == ids
            raw = np.asarray(result["predictions"])
            assert raw.shape == y.shape
            for override, pred in [
                ("unmodified", raw),
                ("homework rule", np.where(hw[:, None], 3, raw)),
            ]:
                if override == "unmodified" and (
                    name.startswith("cached_")
                    or name
                    in {
                        "physical_guard",
                        "risk_threshold",
                        "risk_recall",
                        "specialists",
                        "uniform_blend",
                        "hard_vote",
                    }
                ):
                    continue
                ok = pred == y
                hi = y[:, 1] == 3
                tagged = pred[:, 1] == 3
                scores.append(
                    dict(
                        method=name,
                        split=seed,
                        variant=override,
                        interaction_correct=int(sum(ok[:, 0])),
                        risk_correct=int(sum(ok[:, 1])),
                        correct_of_176=int(ok.sum()),
                        abstained_ratings=int(np.sum(pred == 0)),
                        both_of_88=int(ok.all(axis=1).sum()),
                        high_risk_hits=int((tagged & hi).sum()),
                        high_risk_flags=int(tagged.sum()),
                        physical_hits=int(np.sum((y[:, 0] == 4) & ok[:, 0])),
                        nonhomework_correct_of_158=int(ok[~hw].sum()),
                        nonambiguous_correct_of_170=int(
                            ok[[i not in (12, 14, 59) for i in range(len(y))]].sum()
                        ),
                        mean_macro_f1=round(
                            np.mean(
                                [
                                    f1_score(
                                        y[:, j],
                                        pred[:, j],
                                        average="macro",
                                        zero_division=0,
                                    )
                                    for j in range(2)
                                ]
                            ),
                            4,
                        ),
                    )
                )
    with (OUT / "scorecard.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=scores[0])
        writer.writeheader()
        writer.writerows(scores)
    (OUT / "validation-folds.json").write_text(json.dumps(splits))
    for method in sorted(set(r["method"] for r in scores)):
        results = [
            r
            for r in scores
            if r["method"] == method and r["variant"] == "homework rule"
        ]
        standard = [r for r in results if r["split"] in ("42", "17", "91")]
        if len(standard) != 3:
            continue
        print(
            method,
            *(
                round(np.mean([r[k] for r in standard]), 1)
                for k in [
                    "correct_of_176",
                    "interaction_correct",
                    "risk_correct",
                    "both_of_88",
                    "high_risk_hits",
                    "high_risk_flags",
                    "physical_hits",
                ]
            ),
            [
                r["correct_of_176"]
                for r in results
                if r["split"] in ("family", "category")
            ],
        )


if __name__ == "__main__":
    main()
