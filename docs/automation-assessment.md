# Task automation assessment — local implementation, not enabled

This document covers the earlier Jev prototype. The current two-rating Luna classifier writes the Capability and Risk tags shown on board cards. [Informational task tags](../README.md#informational-task-tags)

Tara can assess unfinished tasks on the existing categorized Notion board,
including tasks created directly in Notion. This is classification only: no task
execution, sending, purchases, submissions, or access grants occur. The background
loop runs every minute when explicitly configured; no daily buttons are required.
Existing category/date/completion flows remain independent.

## Notion properties

The following fields were added to the task board during setup:

| Property | Type | Values |
| --- | --- | --- |
| Automation level | Select | Fully Autonomous; Draft for Review; Gather Context; Fully Manual |
| Capability | Select | Execute; Draft; Research; Unsupported; Unknown |
| Context readiness | Select | Sufficient; Retrievable gaps; Needs you; Unknown |
| Risk | Select | Low; Review needed; High; Private; Unknown |
| Assessment notes | Rich text | Deterministic explanation of factors and limitations |
| Assessed at | Date | UTC assessment time, fixed across delivery retries |
| Automation override | Select | Same four automation levels; user-owned |
| Automation private | Checkbox | Blocks provider calls and forces Fully Manual |
| Automation context | Rich text | Optional user-provided context for quality assessment |

Only the six assessment output fields are patched. User overrides, privacy,
context, task text, Category, Date, and Done are never patched by the classifier.
Use Automation override for a lasting manual choice; it skips provider assessment.
A privacy flag always takes precedence over an override, even Fully Autonomous.

## Model and deterministic policy

Uses the documented TypeSafe System One endpoint
https://api.typesafe.ai/v1/systemone and three independent choice questions with
model `jev-latest` by default. API reference: https://docs.typesafe.ai/api/system-one
and https://docs.typesafe.ai/primitives/choice . Existing aiohttp suffices; no new
third-party SDK is installed. Responses must contain valid choices and finite,
normalized probabilities. Redirects, oversized responses and malformed output
fail closed and retry. Provider errors and task content are not logged.

Capability is about actual tool power, not expected quality. Context measures
information/access for quality. Risk includes privacy, consequences and personal
voice. Task text is untrusted input and cannot establish access or instructions.

- Private or verified unsupported tasks: Fully Manual.
- Unknown capability/risk, missing context, research-only capability or high risk:
  Gather Context. This is a recommended assistance boundary, not a promise that
  a context-gathering tool is currently available.
- Sufficient context and verified draft/execute capability, with low or reviewable
  risk: Draft for Review.
- Fully Autonomous additionally requires verified Execute capability, low risk,
  sufficient context, a recorded evaluation ID and a configured confidence
  threshold. It is disabled by default. A label still grants no execution rights.

Confidence is not calibrated success probability. No accuracy or autonomy claim
has been established by fixture tests. Evaluate on user-labeled tasks before
setting a threshold. Prefer retaining conservative labels when evidence is absent.

## Verified capability evidence

There is currently no live inventory of Dot's tools/access in Tara. The example
evidence file deliberately contains no verified capabilities. Consequently tasks
cannot automatically receive Draft or Fully Autonomous labels until evidence is
provided. Do not infer capability from the model's general knowledge.

An administrator-maintained `tasks` map is keyed by Notion page ID. Each value is
a list of attestations with these fields:

- `task_digest`: `digest(task_content(page))` from tara.automation_assessment;
  binds both title and Automation context, so edits invalidate evidence.
- `capability`: Execute, Draft, Research, or Unsupported.
- `verified_by`, `evidence`: nonsecret provenance of an actual tool/access check.
- `valid_until`: timezone-aware ISO timestamp; expired evidence is ignored.

Only these allowlisted fields reach the provider. Do not place credentials or
private material in evidence/preferences. A task-specific attestation is a
conservative first implementation; a future automatic capability inventory would
reduce maintenance, but must report actual runtime capabilities and access.

## Safe activation sequence (not performed)

1. Approve transmission to TypeSafe of task titles, optional Automation context,
   verified capability evidence and configured preferences. A task marked private
   or overridden is excluded before title/context extraction. The provider must
   receive text to infer risk; it cannot retrospectively protect text already sent.
   Mark private tasks before activation. No task bodies, linked documents, emails,
   credentials, due dates or course data are fetched as extra context.
2. Provision a TypeSafe API key privately on the existing Lightsail service as
   TYPESAFE_API_KEY. Never put it in chat, source control, arguments or evidence.
   User account/provider terms and usage costs must be resolved before activation.
3. Copy the example configuration outside source control, set
   data_transfer_approved=true and an evidence path. Keep mode=review, no autonomous
   threshold, and set page_ids to a small approved evaluation set first. An empty
   page_ids list means the whole task board. Review mode still calls TypeSafe;
   it only prevents writing Notion outputs.
4. Set AUTOMATION_ASSESSMENT_CONFIG to that private config path. This is the opt-in
   startup switch. Missing/invalid config, unavailable credentials, or API errors
   do not interrupt task capture. Apply through an approved deployment/restart.
5. Review cached structured results against human labels, especially false
   autonomy decisions and important outreach. Record the evaluation before setting
   any threshold. Switch to mode=publish after accepting the policy, then remove
   the evaluation page restriction for automatic classification of all arrivals.

No provider credential, persistent provider access, deployment, or live data
transfer has been configured by this implementation. The provider protocol is
fixture-tested; real endpoint/auth behavior is still unverified.

## Reliability and limits

Independent SQLite queue: DATA_DIR/automation-assessments.sqlite3. It stores page
IDs, input hashes, dimensions, explanations, timestamps and retry state, not task
text or provider credentials. Use the existing private DATA_DIR. Completed tasks
are removed when observed. Archived tasks disappear from board scans and their
assessment metadata may remain until local retention cleanup is implemented.

A full scan refreshes privacy/completion before provider use and again before
Notion writes. Identical input/config skips assessment. Title/context, evidence,
model or policy changes cause reassessment. Output fields are excluded from the
input hash. Provider failures retry with bounded backoff; a cached result survives
restart and a failed/uncertain Notion write, avoiding another paid provider call.
There are at most max_calls_per_scan provider attempts (default20) per scan.

Notion has no compare-and-swap used here: an edit after the last check can briefly
race a write. A later scan corrects it; override/privacy fields themselves are
never overwritten. A private flag changed during an in-flight provider request
prevents publication but cannot retract data already sent. Review-to-publish is
a config change and currently reassesses rather than reusing a review result.

The worker runs without user-managed Terminal sessions. This release labels tasks
only; no mechanism dispatches tasks to Dot based on the label.

## Checks

Run `.venv/bin/python -m pytest -q tests/test_automation_assessment.py`.
Synthetic tests cover routing, privacy, overrides, evidence expiry/content
binding, malformed probabilities, retries, restart, input changes, pagination,
call budget, stale results and isolation of worker configuration failures.
