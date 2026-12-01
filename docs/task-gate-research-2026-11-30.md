# Recognizing tasks before assigning Capability and Risk

85 unique board entries carried 69 task and 16 non-task labels from the earlier Astra review. All inference in this study ran locally. The outcome measures agreement with those labels. Small changes to the interpretation of a shorthand entry can change its reference label.

The complete scorecard includes per-class errors, split sensitivity and stress-test results. [All configurations](../data/labeling/task-gate-study/scorecard.csv) · [Private per-entry predictions](../data/labeling/task-gate-study/predictions.csv)

## Thirty representative methods

The full CSV contains 137 configurations, including baselines, alternate prompts, feature sets, thresholds and cascades. Counts here are from the first predetermined five-fold split plan. The mean and range use five different plans of the same 85 items. A frozen rule or zero-shot prompt gives the same answer across plans. “Notes passed” means a non-task would receive Capability and Risk tags. “Tasks skipped” means a task would miss those tags.

| Method | Correct / 85 | Notes passed / 16 | Tasks skipped / 69 | Mean correct (range) | Balanced accuracy¹ | Synthetic / 40 |
|---|---:|---:|---:|---:|---:|---:|
| Allow every entry | 69 | 16 | 0 | 69.0 (fixed score) | 50.0% | 20 |
| Three-rule filter | 79 | 6 | 0 | 79.0 (fixed score) | 81.25% | 26 |
| Word logistic regression | 75 | 9 | 1 | 75.0 (fixed score) | 71.15% | 21 |
| Word, character and category logistic | 75 | 9 | 1 | 74.6 (74–75) | 70.86% | 21 |
| Linear text SVM | 75 | 9 | 1 | 75.0 (fixed score) | 71.15% | 22 |
| NB-weighted text SVM | 76 | 8 | 1 | 74.6 (74–76) | 71.34% | 21 |
| Complement naïve Bayes | 72 | 7 | 6 | 71.6 (71–72) | 71.09% | 24 |
| Five nearest text neighbors | 73 | 7 | 5 | 71.4 (70–73) | 72.38% | 24 |
| Random forest on structural cues | 71 | 4 | 10 | 68.6 (67–71) | 73.23% | 34 |
| Boosted trees on structural cues | 73 | 9 | 3 | 70.6 (69–73) | 66.52% | 23 |
| Small neural net on structural cues | 74 | 9 | 2 | 73.0 (71–74) | 69.7% | 29 |
| Rules + grammatical features and logistic regression | 81 | 2 | 2 | 80.0 (79–81) | 88.7% | 28 |
| GTE embeddings + logistic regression | 67 | 16 | 2 | 67.0 (66–68) | 49.03% | 26 |
| Frozen MiniLM + ridge | 65 | 15 | 5 | 63.4 (60–65) | 48.34% | 23 |
| Partially fine-tuned MiniLM | 68 | 15 | 2 | 67.0 (64–68) | 50.95% | 25 |
| Contrastively tuned MiniLM | 64 | 15 | 6 | 63.8 (61–65) | 48.15% | 25 |
| DeBERTa alone, three prompt pairs | 73 | 4 | 8 | 73.0 (fixed score) | 81.7% | 36 |
| Qwen 7B, short instruction | 74 | 5 | 6 | 74.0 (fixed score) | 80.03% | 36 |
| Qwen 7B, detailed rubric | 63 | 3 | 19 | 63.0 (fixed score) | 76.86% | 39 |
| Qwen 7B, four nearest examples | 72 | 1 | 12 | 73.6 (71–76) | 89.82% | 35 |
| Qwen 7B, two examples per class | 69 | 4 | 12 | 68.8 (66–72) | 80.58% | 35 |
| Rules + SmolLM2 135M, two label orders | 80 | 4 | 1 | 80.0 (fixed score) | 86.78% | 27 |
| Text and structure SVM with auxiliary examples | 81 | 3 | 1 | 79.0 (77–81) | 85.57% | 31 |
| Rules + Qwen 7B, short instruction | 81 | 2 | 2 | 81.0 (fixed score) | 92.3% | 37 |
| Rules + Qwen 7B, detailed rubric | 77 | 2 | 6 | 77.0 (fixed score) | 89.4% | 40 |
| Rules + xsmall DeBERTa | 73 | 3 | 9 | 73.0 (fixed score) | 84.1% | 34 |
| Rules + large DeBERTa, three pairs | 82 | 2 | 1 | 82.0 (fixed score) | 93.03% | 37 |
| Rules + DeBERTa with a fitted decision boundary | 81 | 1 | 3 | 80.2 (78–81) | 93.16% | 40 |
| Choose the rule/model policy on training rows | 80 | 3 | 2 | 80.6 (80–81) | 90.57% | 37 |
| DeBERTa only when lightweight classifiers disagree | 82 | 3 | 0 | 81.4 (81–82) | 88.75% | 33 |

¹ Balanced accuracy gives equal weight to task recall and non-task recall. The mean is across split plans. The synthetic test contains 20 authored pairs, each with one task and one non-task. All synthetic categories were set to Inbox.

## Results that affected the comparison

- The rules sent 21 of 85 entries to a second decision. Their 54 direct task decisions and 10 direct non-task decisions all matched the historical reference. The six non-tasks in the undecided group explain how an allow-by-default rule scores 79/85. Those rules were designed with prior visibility into the board. Their perfect performance on the 64 clear cases deserves prospective testing.
- Rules plus the mean of three DeBERTa prompt pairs matched 82/85, with two notes passed and one genuine task skipped. A single stricter prompt pair passed zero notes and skipped six tasks. A more permissive single pair passed four notes and skipped zero tasks. Changing the prompt affected the tradeoff more than switching between several supervised model families.
- In a separate experiment, the training portion of each outer fold selected one of 14 fixed policies using balanced accuracy, then overall accuracy. The winning policy varied between Qwen and DeBERTa. Its mean and the score of a single policy chosen after inspecting the whole table answer different questions.
- Synthetic augmentation helped some SVMs. At about 16, 33, 50 and 68 real training examples their average correct counts for the augmented structure/text SVM were 74.4, 77.2, 79.0 and 79.0. The sequence samples groups within the training folds. Five plans on one small dataset give limited resolution for a learning curve.
- A strong ranking depended on the input distribution. The three-pair DeBERTa cascade scored 37/40 on the first stress set. The rules alone scored 26/40. On an additional, deliberately difficult set of 32 entries mixing action words with contrasts, reports or cancellations, that same cascade scored 20/32. A rule revision that sent conflicting cues to the model raised this to 23/32 and scored 82/85 on the board. The revision was developed for this failure mode. Standalone short-prompt Qwen scored 29/32, and the detailed Qwen rubric scored 31/32.
- Three lightweight classifiers compared a grammar-based logistic model, an augmented text/shape SVM and a text/shape model for rule exceptions. Majority vote averaged 80/85. Asking DeBERTa only on disagreement after the rules averaged 81.4/85. Across all five plans, it needed the larger model on 7 to 12 of 85 entries. It retained all 69 tasks in every split plan, and passed three or four notes. It scored 33/40 on the first synthetic test and 20/32 on the conflicting-cue test.
- When each of the 64 title families was held out individually and all other history was available for training, the disagreement route matched 82/85. It passed 3 notes, skipped 0 tasks, and called DeBERTa 10 times.
- In the primary plan the non-dominated (notes passed, tasks skipped) pairs were (0, 6), (1, 3), (2, 1) and (3, 0). Which is preferable depends on the consequence of an unnecessary tag versus a missing tag.
- In a replay where each held-out entry arrived in the Inbox category, the category-only classifier matched just 16/85. The word/character/category logistic model averaged 75.0/85 in that replay compared with 74.6/85 with historical categories. The strongest rule/DeBERTa method uses titles alone.
- Off-the-shelf sentence similarity and fine-tuning a small encoder on these labels were weak. Content-free calibration on SmolLM2 scored 36/85. These failures remain in the scorecard.

## Cost on the research Mac

There were zero hosted inference calls and zero API charges. Running a model uses local compute and memory. A dollar saving versus Astra/Sol on the production worker would depend on that worker’s capacity and a measured hosted-call baseline.

| Inference path | Measured warm median | Details |
|---|---:|---|
| Structural rule | 0.007 ms | One item, 120 measurements |
| Augmented text/structure SVM | 0.50 ms | Includes feature extraction. Fitted estimator and vocabulary serialize to 144,665 bytes |
| POS features | 0.57 ms | The logistic prediction head took another 0.10 ms in a separate timing. The tagger JSON download was 1.54 MB compressed |
| SmolLM2 | 114 ms | One local forced-choice prompt. Swapping label order requires two |
| DeBERTa xsmall / large | 370 / 626 ms | Six hypotheses batched for one fallback entry, 12 warm synthetic entries per model |
| Qwen 7B | 1,462 ms | Median locally served request across unique cached real and synthetic prompts, including nearest-example prompts |

A direct replay of the 21 historical fallback entries took a median of 610 ms per fallback. Spread across all 85 historical entries, the second-stage CPU time averaged 164 ms per incoming item. The replay reproduced the saved decisions.

With the local Qwen run finished, a warm CPU replay timed a full three-pair DeBERTa decision for every board entry. The sum was 33.6 seconds for all 85 entries, 8.5 seconds for the 21 deferred by the rules, and 3.8 seconds for the nine deferred by the first split plan’s disagreement policy. These totals isolate the DeBERTa work and exclude the first-stage cost.

Some measurements overlapped other experiment processes. Different batch shapes and concurrency affect latency. The large DeBERTa cascade needed 63 positive/negative hypothesis pairs across 85 inputs, compared with 255 pairs if every title received all three. An exact early stop saved three pairs while preserving every label. A fixed approximate cutoff of 0.25 used 45 pairs and happened to agree on all 85. Reducing pair evaluations does not guarantee the same proportional wall-clock improvement, since hypotheses can run together.

## Evaluation design and remaining uncertainty

- The source SHA-256 is `f9fd122a4f25a3db03c682b9760081de4e1dec95a4c4fecc3e51a2cad133a50f`. Repeated homework, recurring meetings, related links and other manually identified title families were assigned to 64 groups before scoring. Five stratified group folds were repeated with seeds 42, 17, 91, 2029 and 107. Every plan tested each entry exactly once. Each test fold contained three or four non-tasks.
- All corpus-fitted vectorizers, classifiers, few-shot neighbors, thresholds and fine-tuning used the corresponding training fold. Frozen pretrained encoders could score a title independently. Policy selection used only training-fold labels from a set of fixed predictors. Model families, prompts and handcrafted rules were explored on a familiar board. This is exploratory evaluation with no sealed human-labeled test set.
- A separate holdout left each board category out wholesale and purged training rows sharing a held-out title family. The scorecard includes this result for the methods tested under that shift. Across 10,000 bootstrap resamples of title families, the three-pair DeBERTa cascade’s accuracy gain over rules alone ranged from −1.25 to +8.89 percentage points (95% percentile interval). One non-task changes measured non-task recall by 6.25 points.
- The private prediction CSV records title, reference, prediction, method and seed. The two authored synthetic sets are diagnostics and were scored separately. The second was specifically built to challenge rule precedence after studying the first set’s failures.

## Verification

All 137 configurations yielded 85 test predictions in each of the five split plans, for 58,225 recorded predictions. Independently computed confusion matrices matched the scorecard. Flipping the held-out labels in memory and refitting 90 predictors across all five primary folds left every prediction unchanged. Nineteen existing task-rating regression tests passed.

Lowercasing and normalizing whitespace changed 0 of the three-pair cascade’s 85 decisions. Adding sentence-final periods changed 2. These are sensitivity checks on previously seen titles.

## Research cycles and reproduction

- 20:07–20:13 UTC. Established the baseline and grouped folds, fitted sparse and tree models, and evaluated frozen embeddings and paired natural-language inference prompts.
- 20:13–20:20. Compared local Qwen instructions and in-fold examples, partially fine-tuned MiniLM, tested rule/model routing, reduced model size and added synthetic training examples.
- 20:20–20:27. Tested grammatical features, residual learning on ambiguous cases, category shift, cost-sensitive early stopping, learning curves and contradictory linguistic cues.
- 20:27 onward. Compared the 135M-parameter instruction model and prompt calibration, finished repeated Qwen folds, checked error distributions and independently reconstructed confusion matrices from predictions.

The experiments live in `scripts/classifier_research/task_gate_*.py`. Private intermediate artifacts and pinned split indices are in `data/labeling/task-gate-study/`. Use the project Python environment for scikit-learn and a local Transformers/PyTorch environment for the encoders. Run the data, semantic, benchmark, model-specific, policy, challenge, scorecard and verify modules in dependency order. `task_gate_qwen` uses an installed Qwen2.5 7B via loopback Ollama with cloud disabled. MiniLM, xsmall DeBERTa and SmolLM2 local weight revisions are identified in their script paths; GTE and large DeBERTa use pinned cached checkpoints in the semantic script.

The evaluation drew on NB-weighted linear classification, contrastive sentence-encoder tuning, behavioral minimal pairs and content-free prompt calibration. [Wang & Manning](https://aclanthology.org/P12-2018/) · [SetFit](https://arxiv.org/abs/2209.11055) · [CheckList](https://aclanthology.org/2020.acl-main.442/) · [Calibrate Before Use](https://proceedings.mlr.press/v139/zhao21c.html)
