"""Build the auditable aggregate report from the per-method validation scorecard."""

import csv
import json
from collections import defaultdict
from statistics import mean
import numpy as np
from .benchmark_interaction_risk import DATA, OUT, rows, y, groups
from .report_interaction_risk import homework


def main():
    scores = list(csv.DictReader((OUT / "scorecard.csv").open()))
    selected = defaultdict(dict)
    for r in scores:
        if r["variant"] == "homework rule":
            selected[r["method"]][r["split"]] = r
    seeds = ["42", "17", "91"]

    def avg(name, k, ss=seeds):
        return mean(float(selected[name][s][k]) for s in ss)

    ranked = sorted(
        [n for n, v in selected.items() if all(s in v for s in seeds)],
        key=lambda n: (-avg(n, "correct_of_176"), -avg(n, "both_of_88"), n),
    )
    if not ranked:
        return
    header = [
        "# Held-out results for the revised Tara rubric",
        "",
        "88 tasks, two ratings per task. Target labels are the assistant’s proposed relabels, pending human review. Comparison measures agreement with those proposals. Three random assignments of normalized title groups to five folds (seeds 42, 17 and 91). Every row is held out once per assignment. All inputs derive from title and board category. No interpretation notes, old labels, or prior supervised predictions are features.",
        "",
        "The primary comparison applies the same text-based homework rule to every method. Its nine matches coincide with the nine original homework overrides. For cached predicate methods the homework rule runs before training and inference because those nine tasks had no saved predicates. The scorecard also gives raw model scores where available, non-homework results, and results excluding three ambiguous rows.",
        "",
        "Percentages below pool counts across the three standard assignments, which reuse the same tasks. Family and category columns show one stress assignment each. Near-title families use connected components at character TF-IDF cosine ≥0.35. Whole board categories linked by duplicate normalized titles stay together.",
        "",
        "| Method | Interaction | Risk | Overall | Both on same task | Family overall | New category overall | High-risk recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ranked:
        stress = [
            (
                f"{100*int(selected[name][s]['correct_of_176'])/176:.1f}%"
                if s in selected[name]
                else "—"
            )
            for s in ["family", "category"]
        ]
        header.append(
            "| "
            + " | ".join(
                [name]
                + [
                    f"{100*avg(name,k)/den:.1f}%"
                    for k, den in [
                        ("interaction_correct", 88),
                        ("risk_correct", 88),
                        ("correct_of_176", 176),
                        ("both_of_88", 88),
                    ]
                ]
                + stress
                + [f"{100*avg(name,'high_risk_hits')/32:.1f}%"]
            )
            + " |"
        )
    header += [
        "",
        "## Additional partitions",
        "",
        "These partitions reuse the same titles. Candidates with all three additional results are listed whether they improved or weakened.",
        "",
        "| Method | 731 | 2029 | 3991 |",
        "|---|---:|---:|---:|",
    ]
    for n in ranked:
        if all(s in selected[n] for s in ("731", "2029", "3991")):
            header.append(
                "| "
                + n
                + " | "
                + " | ".join(
                    f"{100*int(selected[n][s]['correct_of_176'])/176:.1f}%"
                    for s in ("731", "2029", "3991")
                )
                + " |"
            )
    only = sorted(
        (n for n in selected if n not in ranked and "42" in selected[n]),
        key=lambda n: -int(selected[n]["42"]["correct_of_176"]),
    )
    if only:
        header += [
            "",
            "## Primary-split explorations",
            "",
            "These variants were evaluated on seed 42 only or lack all three standard splits.",
            "",
            "| Method | Interaction / 88 | Risk / 88 | Total / 176 | Both / 88 |",
            "|---|---:|---:|---:|---:|",
        ]
        for n in only:
            r = selected[n]["42"]
            header.append(
                "| "
                + " | ".join(
                    [n]
                    + [
                        r[k]
                        for k in (
                            "interaction_correct",
                            "risk_correct",
                            "correct_of_176",
                            "both_of_88",
                        )
                    ]
                )
                + " |"
            )
    header += [
        "",
        "## Method coverage",
        "",
        "Local experiments include lexical and semantic retrieval, prototype and learned neighbor scoring, direct and contrastive fine-tuning, MLP, random forest, Naive Bayes, SVM, logistic regression, CatBoost, TabICL, factor specialists, local cross-fitted stacking, neighbor error correction, bagging, and risk-threshold calibration. Cached Luna predicates describe the task without seeing its labels. GTE and MiniLM are local text encoders; DeBERTa NLI scores how strongly a task supports each rubric description and task attribute. The zero-NLI result uses the descriptions directly. Supervised NLI variants learn from their scores inside training folds.",
        "",
        "Hosted Luna Decisions scored the revised choices directly. Its experiments include no examples, random or nearest examples, all training examples, prompt-order changes, full rubric wording, demonstration counts, learned and coverage-oriented retrieval, central examples, analogies, label priors, null-prompt calibration, prompt bagging, error memory, and logistic/CatBoost probability stacks with strictly inner-fold Luna predictions. Standalone hosted refusals count as missed ratings. Comparisons of local Qwen prompting use shared batches of up to six held-out tasks with zero examples, random examples or 12 examples selected for the batch. The former Private detector targets a removed level; Jev and the interactive low-reasoning agent are outside this run.",
        "",
        "The keyword and predicate decision lists are exploratory hand-written baselines devised after inspecting the dataset. The single physical task is always absent from its own training fold. On this dataset the physical guard routes tasks with an existing physical-action predicate of at least 0.8 to interaction 4. A single positive example provides little evidence about future precision or recall.",
        "",
    ]
    if (OUT / "learning-curves.csv").exists():
        curves = list(csv.DictReader((OUT / "learning-curves.csv").open()))
        header += [
            "",
            "## Classical training versus validation",
            "",
            "Scores pool the three standard splits. Validation folds stay fixed while the share of each training fold increases. The same homework rule applies to training and validation.",
            "",
            "| Method | Training at full size | Validation at 25% training | 50% | 75% | 100% |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for method in sorted(set(r["method"] for r in curves)):

            def rate(frac, side):
                data = [
                    r
                    for r in curves
                    if r["method"] == method and float(r["share"]) == frac
                ]
                return (
                    100
                    * sum(int(r[side + "_correct"]) for r in data)
                    / (2 * sum(int(r[side + "_tasks"]) for r in data))
                )

            header.append(
                "| "
                + method
                + " | "
                + " | ".join(
                    f"{v:.1f}%"
                    for v in [rate(1, "train")]
                    + [rate(f, "validation") for f in (0.25, 0.5, 0.75, 1)]
                )
                + " |"
            )
    if (OUT / "paired-audit.json").exists():
        audit = json.loads((OUT / "paired-audit.json").read_text())
        header += [
            "",
            "## Paired comparison",
            "",
            "Differences in percentage points against the nested linear baseline. Exploratory 95% intervals resample normalized titles 12,000 times and average repeated predictions within task. They do not correct for selecting winners from many methods.",
            "",
            "| Partition set | Blend | Difference | Interval |",
            "|---|---|---:|---:|",
        ]
        for split, methods in audit.items():
            for method, r in methods.items():
                if "versus_nested_linear_pp" in r:
                    d, lo, hi = r["versus_nested_linear_pp"]
                    header.append(
                        f"| {split} | {method} | {d:+.1f} | {lo:+.1f} to {hi:+.1f} |"
                    )
    header += [
        "",
        "## Reading the leading recipes",
        "",
        "**reverse_equal_blend** retrieves 12 labeled examples from the training fold using the sum of title word, title character, and board-category similarities. It presents the least similar of those 12 first and the closest last. It averages the resulting Luna choice probabilities equally with a logistic regression trained on the same fold. Each dimension takes its highest-scoring label. **two_order_blend** spends two Luna calls and weights lexical logistic regression 50%, nearest-first Luna 25%, and nearest-last Luna 25%. **nested_linear** chooses logistic regression or a linear SVM, regularization, and class balancing separately for each dimension inside four training-only folds.",
        "",
        "The original taxonomy had three outcome labels per task and excluded homework. Its scores have different targets and denominators.",
    ]
    if (OUT / "chronological-validation.csv").exists():
        records = list(csv.DictReader((OUT / "chronological-validation.csv").open()))
        header += [
            "",
            "## Predicting later tasks from earlier tasks",
            "",
            "Used the first half of distinct creation times for initial training, then predicted four successive blocks. Each block trains on strictly earlier tasks and purges earlier normalized-title duplicates of the block. Time is used only to split the snapshot. The model recipes were already studied on this dataset, so this is a retrospective simulation.",
            "",
            "| Method | Correct ratings | Both labels correct |",
            "|---|---:|---:|",
        ]
        ordered = []
        for name in sorted(set(r["method"] for r in records)):
            rs = [r for r in records if r["method"] == name]
            correct = sum(
                int(r["interaction_correct"]) + int(r["risk_correct"]) for r in rs
            )
            exact = sum(
                int(r["interaction_correct"]) * int(r["risk_correct"]) for r in rs
            )
            ordered.append((correct, exact, name, len(rs)))
        for count, exact, name, n in sorted(ordered, reverse=True):
            header.append(
                f"| {name} | {count}/{2*n} ({100*count/(2*n):.1f}%) | {exact}/{n} ({100*exact/n:.1f}%) |"
            )
    (OUT / "report.md").write_text("\n".join(header))
    print("ranked", len(ranked), "winner", ranked[0])


if __name__ == "__main__":
    main()
