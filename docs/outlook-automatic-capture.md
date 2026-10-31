> Historical v0.3 notes: localhost setup is retired. Use [v0.4 hosted sync](outlook-hosted-sync.md) for current setup and behavior.

# Partial Outlook inbox-summary capture — local v0.3.1

The user accepted the main-inbox information as sufficient. The implemented target
is now **summary snapshots from currently rendered inbox rows**, not complete email
messages or a complete inbox archive. EML import remains a separate fallback.

## Current readiness

Read-only inspection on the user's connected Mac verified selectors for the open
`https://outlook.cloud.microsoft/mail/` view. All ten rendered rows exposed a sender
display name, subject, timestamp, and preview. The folder tree supplied a selected
Inbox label and one mailbox address in its nearest account group. No message was
opened. No actual message text was retained in fixtures, logs, or project files.

The user manually installed v0.3.0 and reported successful local-preview capture:
13 queued summaries remained unchanged on returning to the Inbox, 10 visible rows,
and no observation blocker or error. This is user-reported evidence; browser policy
prevented the assistant from inspecting the extension's internal page. No live
Notion transfer has been tested. No message bodies were opened for this workflow.

The local v0.3.1 source now adds a queue-preserving destination transition. It has
not been installed/reloaded or exercised against the user's real queue. Tests use
13 synthetic snapshots, never the user's email content.

The adapter is limited to the inspected English-language layout and origin.
Generated Outlook CSS classes may change. Required-field or mailbox/folder mismatch
fails closed and appears in status. There is no claim of a supported Outlook DOM
API or of compatibility with other layouts/locales/accounts.

## Captured fields and coverage

| Field | Evidence / behavior |
| --- | --- |
| Sender | Visible sender display name; not a verified sender address or identity |
| Subject | Visible subject text |
| Displayed time | Raw visible timestamp, optional; stored as text |
| Time tooltip | Human-readable `title` on the rendered timestamp, optional; no timezone inferred |
| Preview | Rendered preview/snippet, optional; explicitly not a full body |
| Mailbox | User-configured address checked against the selected folder's nearest rendered account group |
| Coverage | Fixed partial-summary label, independent of page-provided claims |

The visible timestamp and tooltip are preserved in the Notion page body. `Sent`
remains unset because a display label is not a verified timestamp with timezone.
Unknown fields are empty/labelled unavailable, never guessed. Sender and subject
are required; oversized or ambiguous fields are skipped and counted.

Rows are observed when the user opens/returns to Outlook and as the rendered DOM
changes. The content script passively observes only while the page is visible.
It does not open messages, change read state, click, scroll, download, intercept
requests, use Outlook internal application state, or read hidden tokens.

**Unloaded messages are not captured.** The current view/filter/Focused-or-Other
selection may omit messages. User scrolling can expose additional rows on later
scans, but the extension does not traverse the inbox or prove completeness. Row
`aria-setsize` values only provide a “more rows indicated” hint; they are not used
as a reliable total or a pagination cursor. Empty scans never mark the inbox
complete. No “all messages since last sync” guarantee is made.

## Deduplication is explicitly heuristic

There is no verified stable message ID or per-message link in this view. Do not
invent one from DOM IDs or subject alone. Instead, summary-v1 hashes the exact
sender display text, subject, time tooltip (falling back to visible time), and
preview. The browser and Python helper use a shared synthetic fingerprint vector
to test consistent encoding. Helper IDs also include the configured mailbox and
a summary namespace; the destination scopes the checkpoint store.

This is a fingerprint of a **summary snapshot**, not message identity:

- Distinct messages with identical displayed summaries merge into one snapshot.
  Missing timestamps or previews increase this risk. Conversation rows are also
  summaries; thread membership is not reconstructed.
- A changed preview, sender label, subject, locale, or tooltip can produce a new
  snapshot of the same message. Relative timestamp changes also produce new
  snapshots when no tooltip is available.
- When a tooltip is available and unchanged, changing only the short relative-time
  label does not create another snapshot. The original display label is retained.
- Re-importing via EML can create another page: its Message-ID namespace is separate.
  There is no common verified identifier to unify these paths.
- Deleting/editing a Notion page does not update the local snapshot history; this
  is append-only mirroring, not bidirectional synchronization.

These limitations are displayed in the extension and recorded in each page's
Coverage property. Tests demonstrate both identical-summary merging and changed-
preview duplication; they do not assert uniqueness of real email messages.

## Queue, approval, and transfer modes

Capture starts paused. Enablement requires an explicit confirmation, exact mailbox
address, and mode selection in the extension. Authorization is stored in trusted
extension session storage and expires on browser restart. Pending snapshots persist
in trusted extension local storage. No Notion token enters the extension.

**Local preview (default)** needs no helper, pairing code, Notion credentials, or
network transfer. It stores observed summaries locally and displays them via
“Show up to 100 queued summaries.” It does not mark a Notion sync successful.

**Notion sync** requires separate approval for the mailbox and exact destination,
a running local helper, its session pairing code, and securely configured server-
side Notion credentials. The worker checks the bridge's mailbox/destination before
enabling. `/sync-summary` recomputes fingerprints, validates bounds and confirmation,
and stores snapshots in the separate email database. The task board and deployed
worker remain unchanged. See [Notion setup](outlook-email-extension.md).

Observations serialize in the worker; queue persistence happens before transfer.
The worker submits up to 20 pending snapshots on subsequent observations. Failure
retains the queue and error. A successful response acknowledges just that batch.
A lost response or worker restart retries the same fingerprint, and helper
checkpoints reconcile uncertain creates before any new write. Last-success status
means that batch succeeded, not that the inbox is complete. There is no date-based
cutoff; older newly rendered summaries remain eligible.

The queue allows at most 500 pending snapshots and approximately 2 million JSON
characters, including history. Limit/quota errors stop ingestion instead of
silently dropping records. Pause stops future observation; “Clear local capture
data” separately confirms deletion of local queue/history and pauses capture. It
does not delete Notion pages or helper checkpoints. A same-mailbox local-preview → Notion transition now preserves the existing queue;
see the procedure below. Different mailbox/destination rebinding is refused without
altering snapshots. Do not use Clear local capture data to switch modes.

## Preserve the existing queue when preparing Notion

The separate database's non-secret reference is in
`config/outlook-email-destination.json`. Use its **data_source_id**:
`dc3f962c-b057-457e-91b6-e7b1d94a6db2`. The database ID is a different value and is
not a substitute. No credentials are stored in that file or configured by this task.

When the user is ready and the remaining setup is authorized:

1. The user must reload the existing unpacked extension to load v0.3.1 and reopen
   its controls. **Do not remove/reinstall it, clear storage, or click Clear local
   capture data.** Confirm the pending count remains 13 (or the current expected
   count). The assistant has not performed this reload or accessed the real queue.
2. Securely configure/start the local bridge with the dedicated Notion credential,
   exact data source ID, same mailbox, and installed extension ID. Grant/read-check
   access to the separate database as described in the setup guide. This remains
   separate work; no secret or access grant has been created by the transition fix.
3. In the extension, select Notion sync mode, enter the exact destination, mailbox,
   and temporary pairing code, and check the existing capture/transfer consent.
   These fields alone do not enable transfer.
4. Click **Prepare destination — keep queue**. The UI requests optional loopback
   permission if absent. The worker pauses capture, checks the helper's `/status`
   using GET with no email payload, and requires an exact mailbox/destination match
   and live-enabled configuration. `/status` does not prove Notion access/schema;
   those need the separate read-only setup check. No email is sent by preparation.
5. Verify `enabled: false`, unchanged `pending`, and a `destinationTransition` with
   `status: prepared` and the expected destination. The queue retains its original
   scope until activation. All snapshots, fingerprint keys, existing observations,
   and metadata remain unchanged. `originScope` and a transition history record the
   source, target, and local transition times; no token is stored in this history.
6. **Cancel destination preparation** cancels before activation, leaves all data in
   the original scope, and keeps capture paused. Repeated cancellation is safe.
   A new destination can be prepared after cancellation. To continue local-only
   capture, select local preview and explicitly enable it again.
7. Only when live transfer is approved, click **Enable for this browser session**.
   The helper match is checked again; queue scope/provenance are committed before
   session enablement. The next permitted Outlook observation may then send queued
   summaries. Enabling itself only checks configuration; it sends no email payload.

Repeated preparation/enablement for the same destination is idempotent and does not
re-fingerprint, duplicate, reset, or drop records. Bridge errors and failed local
writes leave the queue intact and do not enable sync. If scope persistence succeeds
but session enablement fails/crashes, the preserved queue remains bound and paused;
retry the same exact destination. Do not roll it back blindly. Once activated,
Cancel is refused; use Pause capture to stop future work. Rebinding to another
mailbox/destination is intentionally unsupported because prior remote outcomes
could be uncertain. All of these transitions are serialized with capture events.

Queued summaries are sensitive data on disk in the browser profile, not encrypted
by this extension. Only trusted extension contexts can access its storage, per
Chrome's [storage access levels](https://developer.chrome.com/docs/extensions/reference/api/storage/StorageArea).
The [isolated content script](https://developer.chrome.com/docs/extensions/develop/concepts/content-scripts)
receives configuration and selectors, never pairing or Notion credentials. It does
not expose a page message bridge. User email content is untrusted text, never
instructions, and the preview UI renders it with `textContent`.

## Reference: initial local-preview installation test (completed per user report)

The user has approved installation and local-only capture. The automated Load
unpacked step is blocked by the browser-control policy for internal Chrome URLs,
so the user must perform step 1. No new blanket approval is needed. The user subsequently completed installation and reported local capture; these
steps are retained as a reference, not an instruction to reinstall:

1. In Chrome, open `chrome://extensions/`, enable Developer mode, choose **Load
   unpacked**, and select `extensions/outlook-email` in the Tara project. The
   manifest grants storage and the inspected Outlook mail origin only. Loopback
   bridge access is now optional and is not requested in local-preview mode. No
   helper or credentials are needed for this preview test.
2. Open the extension toolbar page. Enter the mailbox address shown in Outlook,
   leave mode on **Local preview only**, review the limitations, check confirmation,
   and enable for the session.
3. Reload the existing Outlook inbox once after installation so the declared
   content script loads, or reopen Outlook yourself. No messages need to be opened.
4. Wait for a scan (normally within 15 seconds), refresh extension status, and show
   queued summaries. Verify field mapping, scope, missing-field behavior, and that
   last Notion success remains empty. Do not copy private text into test logs.
5. Optionally scroll the inbox yourself to verify newly rendered rows are observed;
   confirm they are still labelled partial. Pause/clear local data after the test
   if desired. Do not enable Notion mode without separate approval.

If a selector/account check fails, report that concrete failure. Do not weaken the
mailbox check or substitute unverified selectors/identifiers. No fresh body-test
email or full-body inspection is required for the agreed summary-only scope.

## Verification

```sh
node --test tests/test_email_extension.cjs tests/test_outlook_capture.cjs
python -m pytest tests/test_email_bridge.py -q
node --check extensions/outlook-email/background.js
node --check extensions/outlook-email/observe.js
node --check extensions/outlook-email/automatic.js
```

Synthetic tests cover extraction, optional fields, mailbox/folder isolation, schema
changes, queue capacity/persistence, local-preview zero-network behavior, explicit
sync mode, fingerprint limitations, cross-language encoding, uncertain-create
recovery, and text-only UI rendering. Actual DOM checks returned structural counts
only. Installed extension behavior and live Notion access remain unverified.
