# Filtering keyboard spam from Tara tasks

Two examples reported in use, `asdlkfas` and `Asdfasdlfkja`, reach the semantic classifier. The deployed six-hypothesis DeBERTa comparison gives task intent the higher score for both. Its decision compares intent against notes and references. An unintelligible string can win that comparison.

We kept Tara's rules fixed and tested new decisions only on the titles they pass to the model. The two reported titles were development cases. They do not count toward either holdout.

## Results

Counts are correct decisions. The first holdout helped select the three finalists. The last column is their subsequent test on a separately authored 50-title set, scored once with frozen parameters. An em dash means the method was not advanced. Board scores for learned methods use grouped out-of-fold predictions (seed 42).

| Post-rules method | Historical board /85 | Existing task–note contrasts /72 | Holdout 1 junk /24 | Holdout 1 tasks /18 | Holdout 1 notes /12 | Holdout 2 junk /20 · tasks /18 · notes /12 |
|---|---:|---:|---:|---:|---:|---|
| Current DeBERTa | 82 | 58 | 4 | 18 | 11 | 8 · 18 · 10 |
| Higher DeBERTa cutoff (0.10) | 81 | 61 | 20 | 17 | 11 | — |
| MiniLM binary, without spam labels | 80 | 57 | 6 | 15 | 10 | — |
| MiniLM binary, with spam labels | 80 | 54 | 24 | 12 | 9 | — |
| MiniLM three-way task/note/noise | 79 | 55 | 24 | 12 | 9 | — |
| DeBERTa with explicit meaningful/noise contrast | 79 | 58 | 24 | 17 | 11 | — |
| MiniLM noise detector then current DeBERTa | 83 | 58 | 24 | 16 | 11 | — |
| Eight DeBERTa scores with trained noise detector | 81 | 58 | 24 | 18 | 11 | 20 · 18 · 10 |
| Character noise detector then current DeBERTa | 82 | 58 | 24 | 18 | 11 | 20 · 18 · 10 |
| Qwen2.5 7B with explicit task rubric | 77 | 64 | 24 | 16 | 12 | — |
| DeBERTa with Qwen2.5 7B on low margins | 83 | 61 | 24 | 18 | 12 | 20 · 18 · 12 |

## What the two strongest options do

**Lightweight spam fix.** A logistic model learns English character-pattern likelihood, token count, and the mix of letters, digits, and uppercase characters. It can reject gibberish immediately. Otherwise DeBERTa decides task intent as before. The 32,433-byte compressed model uses the Python standard library for inference. Its decisions matched the original scikit-learn experiment on all 198 non-board cases checked. It made exactly the same board and contrast-set decisions as the current gate across five grouped cross-validation seeds. The final implementation also defers titles containing non-Latin letters to DeBERTa. We checked this safeguard separately. We did not evaluate end-to-end multilingual task accuracy.

**Broader task–note fix.** The second classifier is called only when DeBERTa's absolute mean task–note probability margin is below 0.20. This routed 8 of 85 historical titles to local Qwen. It fixed two extra notes in the fresh test, including “Someone already fixed the printer.” It missed “Flashcards” and “Résumé edits” in development. The 7B model ran on the Mac. Its memory and latency on the AWS worker are unmeasured.

## Data and limits

- The 85 historical board labels stayed frozen. The 21 titles that reached the semantic classifier account for every historical difference. The 72 existing contrast cases and the two new holdouts are authored challenges, and their class proportions should not be interpreted as production prevalence.
- The training CSV contains 357 distinct synthetic noise titles, 148 synthetic tasks, 137 synthetic notes and 30 technical shorthand examples. The character detector also used 80,000 dictionary words for frequencies, a separate 300 clean words, and the training-fold board titles as examples of meaningful text. The frozen board labels remain in the project's private labeling directory.
- The evaluation CSV includes the development cases, both holdouts, and three examples outside the reach of a post-rules classifier. “test asdfasdf,” “Review qzzjx,” and “project aslkdjfa” all pass the existing deterministic rules before any model sees them. New real-world mistakes should be retained separately from these test sets.
- Verification used cached local models. No hosted classification requests or worker changes were required.

## Reproducing the lightweight candidate

From the repository root, with the research Python environment and historical board file available:

```sh
.venv/bin/python -m scripts.classifier_research.task_gate_noise train /tmp/tara-noise.json.gz
.venv/bin/python -m scripts.classifier_research.task_gate_noise check /tmp/tara-noise.json.gz asdlkfas 'Mtg w Priya'
```

The default frequency source is the macOS dictionary at `/usr/share/dict/web2`. Pass `--dictionary` to select a copy. The fixed training and evaluation CSVs are in `scripts/classifier_research/fixtures/`. The exact research drivers, per-title predictions, numeric model scores and portable candidate model are saved locally under `data/labeling/task-gate-robustness/`. Run its `report.py` with `PYTHONPATH=.` from the project root to regenerate the initial score table from the saved results.
