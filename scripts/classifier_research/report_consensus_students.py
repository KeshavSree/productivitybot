"""Prepare the cost-stratified results and verify membership for the consensus benchmark."""

import csv
import json
from collections import Counter
import numpy as np
from .consensus_students import bench, SEEDS
from .report_interaction_risk import homework
from .score_consensus_students import cached_zero_shot, score


def main():
    cached_zero_shot()
    score()
    leaderboard = list(csv.DictReader((bench.OUT / "leaderboard.csv").open()))
    ids = [r["task_id"] for r in bench.rows]
    folds = {}
    for seed in SEEDS:
        folds[seed] = [[ids[i] for i in te] for _, te in bench.partitions(seed)]
        assert sorted(i for fold in folds[seed] for i in fold) == sorted(ids)
    (bench.OUT / "validation-folds.json").write_text(json.dumps(folds, indent=2))
    lines = [
        "# Lower-cost classifiers on the 85-task consensus",
        "",
        "Target: independent modes of the four Luna–logistic predictions, with higher-number tie breaks. These scores measure reproduction of the consensus. They do not establish accuracy against independently reviewed human labels. The 85 tasks and the features used by the teacher are shared. This can favor models that resemble the teacher.",
        "",
        "Three new shuffled five-fold assignments (1049, 8111, 19031); each task is held out once in each. Title groups are kept together. Models and labeled demonstrations are fit or selected using training data only. Text and board category are the only task inputs. No teacher votes, tie flags or consensus labels are input features. All methods receive the same nine-task homework rule. The 510 ratings and 255 task pairs scored here are repeated observations of 85 tasks.",
        "",
        "Cost is compared for classifying a new task once models are fitted. The four-vote reference uses up to four 12-demonstration hosted decisions plus four local predictions. Zero hosted calls avoids API charges. Local Qwen, DeBERTa, and fine-tuning still consume compute. A one-call predicate method asks 16 questions; request count alone does not establish its dollar cost. Cache hits during evaluation are not treated as zero cost in production. No dollar or hardware prices were assumed.",
        "",
        "| Method | Per-task inference | Interaction % | Risk % | Individual ratings % | Both % | Excluding homework % | High-risk recall % |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in leaderboard:
        lines.append(
            "| "
            + " | ".join(
                r[k]
                for k in [
                    "method",
                    "inference",
                    "interaction_correct",
                    "risk_correct",
                    "correct",
                    "exact",
                    "nonhomework_correct",
                    "high_risk_hits",
                ]
            )
            + " |"
        )
    chrono = list(csv.DictReader((bench.OUT / "chronology.csv").open()))
    lines += [
        "",
        "## Retrospective chronological check",
        "",
        "Four successive blocks of later-created tasks. Each training set includes earlier tasks only, with any duplicate validation titles removed. The consensus target itself was generated retrospectively from the same snapshot.",
        "",
        "| Method | Ratings | Task pairs |",
        "|---|---:|---:|",
    ]
    routed = bench.OUT / "chronological-routing.csv"
    if routed.exists():
        chrono.extend(csv.DictReader(routed.open()))
    hosted = bench.OUT / "chronological-validation.csv"
    if hosted.exists():
        present = {r["method"] for r in chrono}
        chrono += [
            r for r in csv.DictReader(hosted.open()) if r["method"] not in present
        ]
    for name in sorted(set(r["method"] for r in chrono)):
        rr = [r for r in chrono if r["method"] == name]
        a, b = np.array(
            [[int(r["interaction_correct"]), int(r["risk_correct"])] for r in rr]
        ).T
        lines.append(
            f"| {name} | {a.sum()+b.sum()}/{2*len(rr)} | {(a*b).sum()}/{len(rr)} |"
        )
    lines += [
        "",
        "## Classical stress splits",
        "",
        "| Method | Near-title families held out | Board categories held out |",
        "|---|---:|---:|",
    ]
    h = np.array([homework(t, c) for t, c in zip(bench.titles, bench.cats)])
    for name in ["linear_svm", "ridge", "complement_nb", "lexical", "random_forest"]:
        vals = []
        for seed in ("family", "category"):
            r = json.loads((bench.OUT / f"{name}_{seed}.json").read_text())
            assert r["ids"] == ids
            p = np.array(r["predictions"])
            p[h] = 3
            vals.append(f"{(bench.y==p).mean()*100:.1f}%")
        lines.append("| " + " | ".join([name] + vals) + " |")
    lines += [
        "",
        "## Interpreting the cost tradeoff",
        "",
        "The SVM is a linear classifier using title-word, title-character and category features. The routing variants first apply the homework rule, then compare the SVM’s two closest class scores in each dimension. The smaller of the two margins controls routing. Thresholds are estimated from inner training folds; the outer validation targets do not set them. Routed tasks use one Luna Decisions call with 12 training examples (closest last) averaged equally with logistic-regression probabilities.",
        "",
        "The 25/50/75 names describe training-fold margin percentiles. The actual percentage of all tasks sent to Luna can be lower because homework is handled directly. The four-example blend uses a shorter prompt than the 12-example reference. The all-training-examples control uses one larger prompt and has uncertain relative token cost. A five-call prompt ensemble was excluded. Qwen used a local 7B model with up to six target tasks per generation, without a hosted API charge.",
        "",
        "Raw fold-by-fold counts are in splits.csv. For costly feature models, saved task attributes are reused only if independent of the old labels; supervised predictions trained on old labels were not used for a new student. Cached no-demonstration Luna outputs depend on the title, category and fixed rubric only. Some scorecard entries are equivalent implementations or controls; they are not independent experiments.",
    ]
    if (bench.OUT / "routing.csv").exists():
        rs = list(csv.DictReader((bench.OUT / "routing.csv").open()))
        for b in ("25", "50", "75"):
            group = [r for r in rs if r["budget"] == b]
            lines.append(
                f"- Margin percentile {b}: {sum(int(r['routed']) for r in group)} routed of {sum(int(r['tasks']) for r in group)} validation predictions."
            )
    (bench.OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
