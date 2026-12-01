# Tara classifier research · November 25, 2026

## Outcome

The best original-split method scored **172/237 individual labels (72.6%)** and **33/79 entire tasks (41.8%)**. It used lexical Luna for capability, a local/Luna blend for context and cross-fitted CatBoost for risk. When frozen and tested on three different partitions, it scored 159, 145 and 162 against plain Luna’s 159, 151 and 157. Its pooled difference was −0.14 percentage points. A paired bootstrap resampling normalized titles (averaging repeats for each task) gave an exploratory 95% interval of −3.1 to +2.8 points. The alternate partitions use the same 79 tasks.

**For matching all three labels**, averaging a local regularized logistic classifier’s probabilities with Luna’s, 50/50 for each label, was simpler and more consistent. Across nine groupings it won on eight and tied on one. Plain Luna averaged 25.0 complete matches per 79; the blend averaged 28.2. Whole-task agreement went from 31.6% to 35.7% (+4.1 points, paired title-cluster bootstrap interval +0.8 to +8.0). Individual-label accuracy went from 65.7% to 65.4% (difference interval −2.6 to +1.9 points). These intervals describe this repeatedly studied benchmark and do not adjust for the many methods explored. The blend did not identify any of the six Private tasks on those nine partitions.

| Locked comparison | Baseline correct labels, totals per partition | Candidate correct labels, same partitions |
|---|---|---|
| Factor specialists | 159, 151, 157 | 159, 145, 162 |
| Residual correction with task attributes | 159, 151, 157 | 160, 154, 159 |
| Late correction using neighbors in prediction space | 153, 150, 158 | 153, 150, 157 |

Averaging five differently sampled sets of examples, also blended with 30% local probabilities, produced 29 whole matches on the original assignment and 27, 29, 29, 26 and 30 on the other five prespecified partitions. These modest changes cost five Luna requests per task. The single-request equal blend was competitive.

## Does similarity make the benchmark circular?

The target’s labels played no role in choosing its examples. In the original folds, removing all available near-title family members affected 17 targets and scored 162/237; removing the same number of randomly chosen training rows per target scored 165/237. Removing prior tasks from the same board category had a much larger effect (135/237 versus 153/237 for removing equally many random rows). These are paired controls with the original test tasks and re-fitted retrieval. Lexical overlap alone did not explain the score; the availability of examples from the same board category mattered.

In a separate stress test keeping near-title families together, plain Luna got 146/237 and the specialists also got 146. With whole categories held out, they got 133 and 127 respectively. The family threshold was title-only character TF-IDF cosine ≥0.35 with transitive grouping; it does not detect every paraphrase.

[Full aggregate scorecard](classifier-research-scores.csv)

## Evaluation design

The benchmark contains 79 human-labeled tasks, 78 normalized titles, and three factors. Homework is a separate override. The primary metric is agreement across 237 factor labels. Secondary metrics are complete agreement on a task and Private hits and false positives. No task with ground truth “current sufficient” is present.

All methods see only the task title and board category at prediction time. The reference uses five grouped folds, seed 42. Examples and supervised fits use the training partition only. Candidate search on the same historical tasks makes this a development benchmark. Changing folds measures partition sensitivity; it does not create new tasks.

## Research decisions made before additional partition tests

After exploratory results on seeds 42, 17 and 91, freeze these two candidates for confirmation against 12-example lexical Luna:

1. **Factor specialists**: Luna for capability; local word/character/category logistic regression blended with Luna for context; shallow CatBoost on cross-fitted Luna and logistic probabilities for risk. Select each blend weight using inner grouped log loss; use the original fixed CatBoost settings (depth 3, 160 iterations).
2. **Residual model with task signals**: start with the fold-trained blends, then fit a regularized correction from the three factors’ out-of-fold probabilities and 16 fixed title/category attributes. Use the same coefficients and regularization recipe as the development run; refit only on each training fold.

Use three additional grouped repartitions (731, 2029, 3991). Separately run a near-title stress test on connected components with title-only character TF-IDF cosine similarity >=0.35 and a category holdout stress test. Normalized duplicates must stay together in every split. Evaluate both candidates regardless of scores. Also show privacy failures and report uncertainty about extrapolating to future tasks. No production changes.

A second fixed experiment tests instability in the choice of examples: retain the full-pool prompt and make four more prompts from independently sampled 70% subsets of the training title groups. Retrieve twelve lexical neighbors from each pool and average the five Luna probability vectors. Compare against a single prompt and a fixed blend of 70% ensemble with 30% local logistic regression. Use seeds 42, 17, 91, 731, 2029, 3991, and the two stress splits; keep weights and membership procedure fixed throughout.

A late candidate corrects errors locally in prediction space. Start with 70% lexical Luna probabilities and 30% logistic probabilities. Retrieve the 12 training rows whose cross-fitted Luna and local probability vectors are closest to the target under Hellinger distance. For each factor label, multiply the base probability by the square root of (observed neighbor count + 1) / (summed predicted neighbor probability + 1). Freeze this rule and compare against single-prompt Luna on three further unused title-group repartitions (1049, 8111, 19031); retain all results. This uses previously researched tasks again, so even a consistent win requires prospective validation.

## What the experiments tested

| Cycle | Trial | Result on the original grouped benchmark |
|---|---|---|
| Controls | Keep the same 12 examples and shuffle their labels within the training fold | 131/237, down from 162. Correct label associations contribute information. |
| Semantic retrieval | Retrieve by 16 label-free Luna judgments, MiniLM sentence embeddings, or mixtures with text similarity | 151/237 for Luna attributes, 148/237 for MiniLM, 149/237 for MiniLM plus lexical similarity. The original lexical selection did better. |
| Supervised training | Train logistic heads on MiniLM; adapt the top two encoder blocks by classification or balanced contrastive pairs | 143/237 frozen, 146/237 after direct training, 147/237 after contrastive training. No full task labels were supplied to the pretrained encoder outside training folds. |
| Training the retriever | Learn which pairs share a factor label; separately, estimate which examples improve Luna on single-demo training trials | Factor-specific selection got 156/237. Learning single-demo utility got 151/237. Better retrieval objectives in the literature did not automatically transfer. |
| Prompt variation | Reverse order, average five prompt views, mask label names, change prompt size, supply training-only error examples | Five-view averaging got 165/237. Four and 28 examples got 148 and 152. Previous-model corrections got 161. |
| Calibration | Divide class probabilities by responses to a content-free target, with the same examples | 146/237 with full division, 154/237 with a damped prior correction. Both underperformed the reference. |
| Cross-fitted training | Combine Luna probabilities with word/character/category logistic probabilities, using four inner folds within each outer training set | Learned mixing got 166/237. CatBoost on those probabilities did particularly well on original-split risk (61/79), but weakened on alternative partitions. |
| Privacy | Split off a Private decision, balance its examples, and test a separate class-balanced detector | The balanced decision tree of prompts caught 2/6 Private tasks on the original split, flagged 4, and dropped to 131/237 overall. Privacy detection remained weak. |
| Blinding input | Remove category from both retrieval and the target prompt; separately remove titles | Titles alone got 141/237. Categories alone got 109/237. The combination matters. |
| Class prototypes | Have Luna choose the matching group of training tasks for each factor | Anonymous central examples got 94/237. Named, target-specific prototypes got 136/237. |
| Learned task attributes | Fit tabular models on 16 Luna predicates, MiniLM components and category; separately fit them on cross-fitted probabilities | Feature-only TabICL got 152/237. TabICL using cross-fitted probabilities got 154/237, including one Private hit. |

The single-prompt baseline has two recorded scores. The original experiment respected the API's returned choice: 162/237 and 27 exact. Probability-based comparisons use a consistent first-maximum rule: 163/237 and 28 exact. Inspection found one context result with a 0.50/0.50 tie. Other choices matched.

The 16 task attributes were specified in advance of signal extraction and saw only titles and categories. Three individual attribute answers were refused; each was recorded locally as missing and fed downstream as 0.5. Inner-fold tuning chose model weights without access to the outer test answers. A canary test changed every held-out answer and verified that local predictions, Luna requests/results, and supervised retrieval scores stayed identical.

## Research references

The implementations are adaptations for Tara’s data and Decisions API. This evaluation does not reproduce the published benchmarks.

- [Selecting similar in-context examples, Liu et al.](https://aclanthology.org/2022.deelio-1.10/), [learning prompt retrievers, Rubin et al.](https://aclanthology.org/2022.naacl-main.191/), and [coverage-based selection, Gupta et al.](https://aclanthology.org/2023.findings-emnlp.930/) motivated lexical, learned, and diversity-based comparisons.
- [Rethinking demonstrations, Min et al.](https://aclanthology.org/2022.emnlp-main.759/), [prompt order, Lu et al.](https://aclanthology.org/2022.acl-long.556/), and [contextual calibration, Zhao et al.](https://proceedings.mlr.press/v139/zhao21c.html) motivated the shuffled-label, order and blank-target controls.
- [Concept bottleneck models, Koh et al.](https://proceedings.mlr.press/v119/koh20a.html) motivated the fixed task attributes. Tara used model-predicted attributes without human concept supervision. [The MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) documents the pretrained encoder and pooling procedure. [TabICL](https://github.com/soda-inria/tabicl) supplied the local tabular model.
- [Prototypical networks, Snell et al.](https://arxiv.org/abs/1703.05175) and [COBRA, Biau et al.](https://doi.org/10.1016/j.jmva.2015.04.007) motivated class representatives and neighborhoods based on predictions. Neither method was copied verbatim.
- [Cawley and Talbot](https://www.jmlr.org/papers/v11/cawley10a.html) explain why model selection can overfit a benchmark. The held-out-fold tests, alternate partitions, and full record of regressions address parts of that risk; another sample of tasks is still needed.

## Reproduction and verification

Run from the repository root. These commands use saved predictions and require no API calls:

```sh
.venv/bin/python -m scripts.classifier_research.verify_classifier_evaluation
.venv/bin/python -m scripts.classifier_research.report_factor_benchmark
.venv/bin/python -m scripts.classifier_research.export_classifier_scores
.venv/bin/python -m scripts.classifier_research.benchmark_stacked_factors --offline --seeds 42 17 91
```

[Research code](../scripts/classifier_research) uses the private files under `data/labeling`. The CSV contains aggregate scores only. Each score was recomputed from 79 ordered predictions and checked against its saved counts. Macro-F1 averages the three factors, using ground-truth classes observed in this benchmark. The `prompt-empty` rows are content-free controls, not task classifiers. Variants sharing underlying requests are recorded separately. No task labels or predictions were written to Notion or the running worker.

The optional offline encoder and tabular runs used an isolated temporary Python environment. PyTorch 2.15.0, Transformers 4.57.6, scikit-learn 1.9.1, CatBoost 1.2.10, and TabICL 2.2.0 were used there. MiniLM revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. TabICL classifier checkpoint: `tabicl-classifier-v2-20260212.ckpt` at publisher revision `4dcd344ece2c00be9e831fdd35bed57b5ad83e19`. The encoder used local safetensors; TabICL used weights-only loading. These are research dependencies, separate from Tara’s worker.

## Checks

Research session started at 22:58 UTC and ran past 23:28 UTC. All 356 aggregate score rows (82 method/configuration/control names) were validated against saved predictions. Forty automation-assessment tests and 38 JavaScript tests passed. The broader Python suite had unrelated Notion fixture failures; its loopback-enabled rerun was interrupted after seven failures and 80 passes while waiting in that test module.
