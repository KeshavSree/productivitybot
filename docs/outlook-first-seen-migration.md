# First seen: local implementation and pending rollout

Deployed 2026-10-29 UTC after explicit rollout approval. See verification below. No credentials or pairing were changed; queue and checkpoints were preserved.

## Meaning and schema

Add to the separate Outlook Inbox data source
`dc3f962c-b057-457e-91b6-e7b1d94a6db2`:

| Property | Notion type | Meaning |
| --- | --- | --- |
| First seen | date | UTC time Tara first durably accepted this snapshot; arrival proxy, not Outlook received time |
| First seen source | rich_text | `Tara service receipt (arrival proxy)` for new receipts; `Notion creation time (legacy fallback)` for legacy rows |

Sort First seen descending for freshness. Equal timestamps are allowed (batch
members may share a millisecond); they do not establish arrival order within a batch.
Notion may display dates in the viewer's timezone; stored values include UTC offset.
Original Outlook displayed time and tooltip remain verbatim in the page body;
Sent remains empty for rendered summaries. No extension update or re-pairing needed.
Heuristic snapshot identities remain unchanged: changing previews may create another
snapshot, while identical rows can merge. First seen is per snapshot, not a proof of
unique message identity or actual email arrival.

## Durable implementation

`email_receipts(id PRIMARY KEY, first_seen TEXT)` is an additive SQLite table.
New timestamps use the service clock in UTC with millisecond precision and are
inserted in the same transaction as the outbox, before durable acknowledgment.
Client-provided timestamps are ignored. INSERT OR IGNORE preserves the earliest
recorded value across repeated captures, lost HTTP responses and process restarts.
Delivery reads this table and includes the date/provenance in the single Notion
page creation request. Existing reconciliation never rewrites those properties.
Receipt entries survive outbox removal. No browser storage or task schema changes.

At startup, legacy message IDs/outbox IDs are seeded with NULL, not upgrade time.
An old pending payload without a known receipt retains an empty First seen with
`Unknown legacy receipt; backfill required` until an approved backfill uses its
Notion creation time. No payload, queue, device, or checkpoint is cleared.

## Verified live evidence (read-only, 2026-10-29 UTC)

Lightsail browser SSH reached tara-worker at 16.58.136.14. SQLite column inspection:
messages has scope/id/state/page; email_outbox has id/payload/error; status has
scope/value. There is no per-entry timestamp. Status contains only the latest batch
success, which cannot establish individual receipt times. 30 done, 0 pending,
0 errors; latest sync 2026-10-28T22:21:56.591804+00:00. No message text or secrets
were read for this inspection.

## Proposed migration, requires rollout/backfill authorization

1. Read current Notion schema and page IDs/Email IDs/created_time/new properties
   through the authorized Notion connection; paginate fully. Do not export bodies.
   Recheck server counts and receipt table at execution time.
2. Add the two properties above without renaming/removing existing properties.
   Deploy the two Python files email_api.py and email_bridge.py using the existing
   release/rollback procedure and briefly restart Tara. Keep the SQLite database,
   pairing, credentials, extension and task service configuration intact. Schema
   must precede code because validation now requires these two properties.
3. Build a reviewed mapping by Email ID for legacy pages. Prefer an actual recorded
   per-entry receipt if present at execution time; otherwise use that page's exact
   Notion created_time. Never use batch lastSuccess, filesystem dates, current time,
   or parse ambiguous Outlook display labels as historic receipt time.
4. Backfill only empty First seen fields, setting matching provenance in the same
   page update. Skip already populated dates, flag conflicting/malformed values or
   duplicate Email IDs for review. Never overwrite a service receipt. Persist no
   copied email text. A rerun skips completed rows. Do not relabel fallback as a
   service receipt or actual arrival time. Old SQLite receipt NULLs may remain NULL:
   completed checkpoints already prevent recreation, and Notion holds the fallback.
5. Set the Inbox view to descending First seen if authorized. Verify property types,
   legacy date equality to created_time, new delivery timestamps and repeat-capture
   stability. Check health and separate task behavior; retain prior release rollback.

The dedicated worker integration currently has Read + Insert only. New-page dates
need no additional scope. Backfilling existing pages requires an already authorized
Notion editing connection or user edits; do not add Update content to the worker
integration without separate action-time approval. No new credential is needed for
normal new-entry delivery. Rollback leaves added columns/properties harmlessly in
place and must not delete pending mail or receipt data.

## Validation

Synthetic tests cover atomic receipt/outbox rollback, duplicate and restart
stability, offline and uncertain-create retries, ignoring a supplied client date,
legacy unknown timestamps, distinct UTC ordering across the Indianapolis DST
fallback, and Notion payload separation from Outlook's displayed time.


## Approved rollout verification (2026-10-29 UTC)

Parent confirmed exact date/rich_text fields exist before restart, then reported
all 30 historical rows backfilled through the existing Notion connector using
`Notion creation time (historical fallback; not actual email arrival)` provenance.
Parent observed the connector normalizes these fallback dates to minute precision;
compare creation minutes, not exact seconds. For deterministic sorting use First
seen descending and created_time/Email ID as stable tie-breakers. No view sorting
change was made by this deployment. The service retains millisecond-precision UTC
receipts in SQLite for new entries, regardless of Notion display precision.

Using Lightsail browser SSH, staged only email_api.py and email_bridge.py into
`/opt/tara/releases/f59d9f1-email-first-seen`, after verifying old file hashes and
exact new file hashes against tested local source. Prior release
`/opt/tara/releases/f59d9f1-email-v040` remains available. Activated the new release
via atomic /opt/tara/app symlink replacement and restarted tara with health-gated
rollback. HTTPS certificate verification stayed enabled.

Verified HTTPS /health: status=ok, capture_enabled=true, notion_configured=true.
After restart: 30 done checkpoints, 0 pending, 0 errors, 1 paired device and 0
revoked. New receipt table contains 30 legacy NULL timestamps, as intended; this
does not overwrite the separately backfilled Notion values. No legacy receipt was
invented from deployment time.

Deployed-runtime smoke test used a temporary synthetic SQLite database and fake
Notion client with zero network calls. Duplicate acceptance, restart and lost
create-response reconciliation preserved the timestamp and created once. Local
regressions: 43 Python and 35 JavaScript passed; focused timestamp rerun: 6 passed;
compile and whitespace checks passed. No synthetic entries were inserted in the
production database. New real-email timestamp delivery has not yet been observed
since this deployment; no claim of that end-to-end verification is made.
