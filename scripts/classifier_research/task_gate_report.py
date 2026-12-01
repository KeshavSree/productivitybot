"""Write a readable, aggregate-only research report from checked scorecard records."""
import csv,json,statistics
from .task_gate_data import ROOT,OUT
from .task_gate_scorecard import get

PICKS=[
('Always task','Allow every entry'),('Structural rule','Three-rule filter'),
('Word logistic','Word logistic regression'),('Word + character + category logistic','Word, character and category logistic'),
('Linear SVM','Linear text SVM'),('NB log-odds SVM','NB-weighted text SVM'),('Complement NB','Complement naïve Bayes'),
('Text cosine 5','Five nearest text neighbors'),('Structure random forest','Random forest on structural cues'),
('Structure histogram boosting','Boosted trees on structural cues'),('Structure MLP','Small neural net on structural cues'),
('Rule then POS syntax logistic','Rules + grammatical features and logistic regression'),
('Title GTE logistic','GTE embeddings + logistic regression'),('MiniLM frozen ridge','Frozen MiniLM + ridge'),
('MiniLM supervised tuning','Partially fine-tuned MiniLM'),('MiniLM contrastive tuning','Contrastively tuned MiniLM'),
('DeBERTa rubric mean','DeBERTa alone, three prompt pairs'),('Qwen short','Qwen 7B, short instruction'),
('Qwen rubric','Qwen 7B, detailed rubric'),('Qwen closest four','Qwen 7B, four nearest examples'),
('Qwen balanced four','Qwen 7B, two examples per class'),('Rule then Smol order ensemble','Rules + SmolLM2 135M, two label orders'),
('Aux shape SVM w0.25','Text and structure SVM with auxiliary examples'),
('Rule then Qwen short','Rules + Qwen 7B, short instruction'),('Rule then Qwen rubric','Rules + Qwen 7B, detailed rubric'),
('Gate NLI xsmall plain mean','Rules + xsmall DeBERTa'),('Rule then DeBERTa','Rules + large DeBERTa, three pairs'),
('Residual NLI all','Rules + DeBERTa with a fitted decision boundary'),('Train-selected fixed policy','Choose the rule/model policy on training rows'),
('Rules then disagreement then NLI','DeBERTa only when lightweight classifiers disagree')]
def main():
    table=list(csv.DictReader((OUT/'scorecard.csv').open()));lookup={r['method']:r for r in table}
    text=[]
    def line(s=''):text.append(s)
    line('# Recognizing tasks before assigning Capability and Risk')
    line()
    line('85 unique board entries carried 69 task and 16 non-task labels from the earlier Astra review. All inference in this study ran locally. The outcome measures agreement with those labels. Small changes to the interpretation of a shorthand entry can change its reference label.')
    line()
    line('The complete scorecard includes per-class errors, split sensitivity and stress-test results. [All configurations](../data/labeling/task-gate-study/scorecard.csv) · [Private per-entry predictions](../data/labeling/task-gate-study/predictions.csv)')
    line()
    line('## Thirty representative methods')
    line()
    line(f'The full CSV contains {len(table)} configurations, including baselines, alternate prompts, feature sets, thresholds and cascades. Counts here are from the first predetermined five-fold split plan. The mean and range use five different plans of the same 85 items. A frozen rule or zero-shot prompt gives the same answer across plans. “Notes passed” means a non-task would receive Capability and Risk tags. “Tasks skipped” means a task would miss those tags.')
    line()
    line('| Method | Correct / 85 | Notes passed / 16 | Tasks skipped / 69 | Mean correct (range) | Balanced accuracy¹ | Synthetic / 40 |')
    line('|---|---:|---:|---:|---:|---:|---:|')
    for name,pretty in PICKS:
        r=lookup[name];b=r['min_correct']+'–'+r['max_correct'] if r['min_correct']!=r['max_correct'] else 'fixed score'
        line(f"| {pretty} | {r['correct_of_85']} | {r['ideas_passed_of_16']} | {r['tasks_skipped_of_69']} | {r['mean_correct']} ({b}) | {r['mean_balanced_pct']}% | {r['synthetic_correct_of_40']} |")
    line()
    line('¹ Balanced accuracy gives equal weight to task recall and non-task recall. The mean is across split plans. The synthetic test contains 20 authored pairs, each with one task and one non-task. All synthetic categories were set to Inbox.')
    line()
    line('## Results that affected the comparison')
    line()
    line('- The rules sent 21 of 85 entries to a second decision. Their 54 direct task decisions and 10 direct non-task decisions all matched the historical reference. The six non-tasks in the undecided group explain how an allow-by-default rule scores 79/85. Those rules were designed with prior visibility into the board. Their perfect performance on the 64 clear cases deserves prospective testing.')
    line('- Rules plus the mean of three DeBERTa prompt pairs matched 82/85, with two notes passed and one genuine task skipped. A single stricter prompt pair passed zero notes and skipped six tasks. A more permissive single pair passed four notes and skipped zero tasks. Changing the prompt affected the tradeoff more than switching between several supervised model families.')
    line('- In a separate experiment, the training portion of each outer fold selected one of 14 fixed policies using balanced accuracy, then overall accuracy. The winning policy varied between Qwen and DeBERTa. Its mean and the score of a single policy chosen after inspecting the whole table answer different questions.')
    line('- Synthetic augmentation helped some SVMs. At about 16, 33, 50 and 68 real training examples their average correct counts for the augmented structure/text SVM were 74.4, 77.2, 79.0 and 79.0. The sequence samples groups within the training folds. Five plans on one small dataset give limited resolution for a learning curve.')
    line('- A strong ranking depended on the input distribution. The three-pair DeBERTa cascade scored 37/40 on the first stress set. The rules alone scored 26/40. On an additional, deliberately difficult set of 32 entries mixing action words with contrasts, reports or cancellations, that same cascade scored 20/32. A rule revision that sent conflicting cues to the model raised this to 23/32 and scored 82/85 on the board. The revision was developed for this failure mode. Standalone short-prompt Qwen scored 29/32, and the detailed Qwen rubric scored 31/32.')
    line('- Three lightweight classifiers compared a grammar-based logistic model, an augmented text/shape SVM and a text/shape model for rule exceptions. Majority vote averaged 80/85. Asking DeBERTa only on disagreement after the rules averaged 81.4/85. Across all five plans, it needed the larger model on 7 to 12 of 85 entries. It retained all 69 tasks in every split plan, and passed three or four notes. It scored 33/40 on the first synthetic test and 20/32 on the conflicting-cue test.')
    leave=get('leave-one-family-out.json')
    line(f"- When each of the {leave['groups']} title families was held out individually and all other history was available for training, the disagreement route matched {leave['metrics']['correct']}/85. It passed {leave['metrics']['allowed_ideas']} notes, skipped {leave['metrics']['skipped_tasks']} tasks, and called DeBERTa {leave['fallbacks']} times.")
    line('- In the primary plan the non-dominated (notes passed, tasks skipped) pairs were (0, 6), (1, 3), (2, 1) and (3, 0). Which is preferable depends on the consequence of an unnecessary tag versus a missing tag.')
    line('- In a replay where each held-out entry arrived in the Inbox category, the category-only classifier matched just 16/85. The word/character/category logistic model averaged 75.0/85 in that replay compared with 74.6/85 with historical categories. The strongest rule/DeBERTa method uses titles alone.')
    line('- Off-the-shelf sentence similarity and fine-tuning a small encoder on these labels were weak. Content-free calibration on SmolLM2 scored 36/85. These failures remain in the scorecard.')
    line()
    line('## Cost on the research Mac')
    line()
    line('There were zero hosted inference calls and zero API charges. Running a model uses local compute and memory. A dollar saving versus Astra/Sol on the production worker would depend on that worker’s capacity and a measured hosted-call baseline.')
    line()
    light=get('lightweight-runtime.json');pos=get('pos-latency.json');smol=get('smol-runtime.json');runtime=get('nli-runtime.json')
    cache=[json.loads(p.read_text())['duration_ns']/1e6 for p in (OUT/'local-qwen-cache').glob('*.json')]
    line('| Inference path | Measured warm median | Details |')
    line('|---|---:|---|')
    line(f"| Structural rule | {light['Structural rule']['median_ms']:.3f} ms | One item, 120 measurements |")
    line(f"| Augmented text/structure SVM | {light['Aux shape SVM w0.25']['median_ms']:.2f} ms | Includes feature extraction. Fitted estimator and vocabulary serialize to {light['Aux shape SVM w0.25']['fitted_bytes']:,} bytes |")
    line(f"| POS features | {pos['median_ms']:.2f} ms | The logistic prediction head took another {light['POS logistic head only']['median_ms']:.2f} ms in a separate timing. The tagger JSON download was 1.54 MB compressed |")
    line(f"| SmolLM2 | {smol['median_one_prompt_ms']:.0f} ms | One local forced-choice prompt. Swapping label order requires two |")
    line(f"| DeBERTa xsmall / large | {runtime['xsmall-3']['median_ms']:.0f} / {runtime['large-3']['median_ms']:.0f} ms | Six hypotheses batched for one fallback entry, 12 warm synthetic entries per model |")
    line(f"| Qwen 7B | {statistics.median(cache):,.0f} ms | Median locally served request across unique cached real and synthetic prompts, including nearest-example prompts |")
    line()
    if (OUT/'routed-runtime.json').exists():
        timing=get('routed-runtime.json')
        line(f"A direct replay of the 21 historical fallback entries took a median of {timing['fallback_median_ms']:.0f} ms per fallback. Spread across all 85 historical entries, the second-stage CPU time averaged {timing['amortized_ms']:.0f} ms per incoming item. The replay reproduced the saved decisions.")
        line()
    if (OUT/'full-runtime.json').exists():
        totals=get('full-runtime.json')['secondary_compute_total_seconds']
        line(f"With the local Qwen run finished, a warm CPU replay timed a full three-pair DeBERTa decision for every board entry. The sum was {totals['all_85']:.1f} seconds for all 85 entries, {totals['rule_routed_21']:.1f} seconds for the 21 deferred by the rules, and {totals['disagreements_9']:.1f} seconds for the nine deferred by the first split plan’s disagreement policy. These totals isolate the DeBERTa work and exclude the first-stage cost.")
        line()
    line('Some measurements overlapped other experiment processes. Different batch shapes and concurrency affect latency. The large DeBERTa cascade needed 63 positive/negative hypothesis pairs across 85 inputs, compared with 255 pairs if every title received all three. An exact early stop saved three pairs while preserving every label. A fixed approximate cutoff of 0.25 used 45 pairs and happened to agree on all 85. Reducing pair evaluations does not guarantee the same proportional wall-clock improvement, since hypotheses can run together.')
    line()
    line('## Evaluation design and remaining uncertainty')
    line()
    line('- The source SHA-256 is `f9fd122a4f25a3db03c682b9760081de4e1dec95a4c4fecc3e51a2cad133a50f`. Repeated homework, recurring meetings, related links and other manually identified title families were assigned to 64 groups before scoring. Five stratified group folds were repeated with seeds 42, 17, 91, 2029 and 107. Every plan tested each entry exactly once. Each test fold contained three or four non-tasks.')
    line('- All corpus-fitted vectorizers, classifiers, few-shot neighbors, thresholds and fine-tuning used the corresponding training fold. Frozen pretrained encoders could score a title independently. Policy selection used only training-fold labels from a set of fixed predictors. Model families, prompts and handcrafted rules were explored on a familiar board. This is exploratory evaluation with no sealed human-labeled test set.')
    line('- A separate holdout left each board category out wholesale and purged training rows sharing a held-out title family. The scorecard includes this result for the methods tested under that shift. Across 10,000 bootstrap resamples of title families, the three-pair DeBERTa cascade’s accuracy gain over rules alone ranged from −1.25 to +8.89 percentage points (95% percentile interval). One non-task changes measured non-task recall by 6.25 points.')
    line('- The private prediction CSV records title, reference, prediction, method and seed. The two authored synthetic sets are diagnostics and were scored separately. The second was specifically built to challenge rule precedence after studying the first set’s failures.')
    line()
    line('## Verification')
    line()
    line('All 137 configurations yielded 85 test predictions in each of the five split plans, for 58,225 recorded predictions. Independently computed confusion matrices matched the scorecard. Flipping the held-out labels in memory and refitting 90 predictors across all five primary folds left every prediction unchanged. Nineteen existing task-rating regression tests passed.')
    if (OUT/'formatting.json').exists():
        f=get('formatting.json')
        line()
        line(f"Lowercasing and normalizing whitespace changed {f['lowercase']['changed_predictions']} of the three-pair cascade’s 85 decisions. Adding sentence-final periods changed {f['terminal_period']['changed_predictions']}. These are sensitivity checks on previously seen titles.")
    line()
    line('## Research cycles and reproduction')
    line()
    line('- 20:07–20:13 UTC. Established the baseline and grouped folds, fitted sparse and tree models, and evaluated frozen embeddings and paired natural-language inference prompts.')
    line('- 20:13–20:20. Compared local Qwen instructions and in-fold examples, partially fine-tuned MiniLM, tested rule/model routing, reduced model size and added synthetic training examples.')
    line('- 20:20–20:27. Tested grammatical features, residual learning on ambiguous cases, category shift, cost-sensitive early stopping, learning curves and contradictory linguistic cues.')
    line('- 20:27 onward. Compared the 135M-parameter instruction model and prompt calibration, finished repeated Qwen folds, checked error distributions and independently reconstructed confusion matrices from predictions.')
    line()
    line('The experiments live in `scripts/classifier_research/task_gate_*.py`. Private intermediate artifacts and pinned split indices are in `data/labeling/task-gate-study/`. Use the project Python environment for scikit-learn and a local Transformers/PyTorch environment for the encoders. Run the data, semantic, benchmark, model-specific, policy, challenge, scorecard and verify modules in dependency order. `task_gate_qwen` uses an installed Qwen2.5 7B via loopback Ollama with cloud disabled. MiniLM, xsmall DeBERTa and SmolLM2 local weight revisions are identified in their script paths; GTE and large DeBERTa use pinned cached checkpoints in the semantic script.')
    line()
    line('The evaluation drew on NB-weighted linear classification, contrastive sentence-encoder tuning, behavioral minimal pairs and content-free prompt calibration. [Wang & Manning](https://aclanthology.org/P12-2018/) · [SetFit](https://arxiv.org/abs/2209.11055) · [CheckList](https://aclanthology.org/2020.acl-main.442/) · [Calibrate Before Use](https://proceedings.mlr.press/v139/zhao21c.html)')
    (ROOT/'docs/task-gate-research-2026-11-30.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
