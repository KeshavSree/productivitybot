> Historical v0.3 notes: localhost setup is retired. Use [v0.4 hosted sync](outlook-hosted-sync.md) for current setup and behavior.

# Outlook → Notion email mirror (local development v0.3.1)

The user accepted a partial inbox-summary mirror. The rendered-summary adapter is
implemented using read-only inspected selectors. The user reports successful local
capture on installed v0.3.0; the v0.3.1 queue-preserving destination transition is
local source only and has not been reloaded or enabled. See
[summary capture, fingerprint limitations, and test steps](outlook-automatic-capture.md).
This guide covers the EML fallback and the shared secure Notion setup.

The fallback in this opt-in Chrome/Edge Manifest V3 extension reviews user-selected Outlook `.eml`
exports and manually mirrors their plain-text MIME bodies to a **separate email
Notion database**. It does not start with Tara, change the task board, or modify
the deployed Railway worker. The existing Tara bot does not gain email commands;
the resulting database can be read through an approved Notion connection once
access is granted. Email content should be treated as untrusted source material,
not instructions to Tara.

## What was built, and what still needs approval

Local development and synthetic tests only. Nothing has been installed, no
credentials created, no mailbox exported, and no Notion pages written.
Before live use, obtain approval for extension installation, the particular
mailbox/export workflow, the destination database, and the connection's read/write
access. Confirm that sharing email to that Notion workspace is permitted. General
permission to export email alone does not establish destination access.

A passive isolated-world content script is now declared for the inspected Outlook mail
origin (`outlook.cloud.microsoft`). It reads no email while disabled. A summary-only adapter is shipped for
the inspected outlook.cloud.microsoft layout; installed behavior remains untested. The disabled ChatGPT Outlook OAuth application is not used. There is no Outlook
API, hidden-token reuse, download interception, or
authentication bypass. If the permitted Download/Save as action is unavailable or
restricted, stop and ask the user/administrator for an approved access path.

## Capture and coverage

Microsoft documents [Download in Outlook on the web, and Save as in new Outlook](https://support.microsoft.com/en-us/outlook/mail/save-an-outlook-message-as-a-eml-file-a-pdf-file-or-as-a-draft).
Use that action yourself on messages you want to mirror, then choose the resulting
EML files in the extension. Actual availability in this organization's mailbox
has **not** been verified. MSG, PST, HTML-only messages, encrypted messages,
missing/invalid Message-ID exports, and malformed MIME are rejected in v0.1.
Attachments (including attached messages), remote images, and HTML are not mirrored.
Raw selected files reach only the loopback helper for MIME parsing; only extracted
text and supported headers are sent to Notion.

This is an explicit-export first version, **not automatic “all messages since last
inbox visit” capture**. There is no inbox enumeration, unread tracking, timestamp
cutoff, or guarantee of complete bodies beyond the exported plain-text MIME part.
Last successful sync means every unique message in that selected batch completed;
oldest/newest dates come from sender-supplied Date headers, not verified received
timestamps or a complete mailbox coverage interval. Missing dates display unknown.
Re-export overlapping messages freely: dates never cause an older message to be
skipped. Keep a consistent mailbox label because EML does not prove account
ownership, and that label is part of deduplication identity.

## Installation and preview (after approval)

1. Use Chrome or Edge's extensions page, enable developer mode, and **Load unpacked**
   `extensions/outlook-email`. Do not load the repository root. Copy its extension ID.
   The extension requests local/session storage and content
   script access to the inspected outlook.cloud.microsoft mail origin. Loopback host
   access is optional and requested only by the bridge-backed modes. It has no cookies,
   tabs-reading, or Notion host permissions. Chromium host patterns cannot restrict
   the port; the extension's CSP and fetch URL restrict requests to port 8766.
2. In the project virtual environment, install the existing `requirements.txt` if
   needed. No new Python dependency is required. Run the bridge from the repo root:

   ```sh
   python -m tara.email_bridge --extension-id YOUR_EXTENSION_ID --mailbox sample@example.invalid
   ```

   This defaults to **preview-only**, even if credentials exist in the environment.
   It binds `127.0.0.1:8766`, uses a POSIX single-process file lock (macOS/Linux), and
   prints a fresh session pairing code. Windows requires a file-lock adaptation.
3. Open the extension via its toolbar button, then choose **Manual EML import fallback**. Paste the session code and connect.
   It stays in the tab's memory; closing the tab clears it. A helper restart changes
   the code. Do not put it in source files or share terminal logs containing it.
4. Select `tests/fixtures/email/plain.eml` for a synthetic preview. Expand the
   message and inspect the body. Preview performs no Notion requests.

Select 1–20 files, at most 5 MiB total (each file at most 5 MiB). Plain-text bodies
are limited to 100,000 characters and 350,000 JSON-encoded bytes. Oversized content
is rejected, never silently truncated. Subject/From/To headers are limited to
2,000 characters. Cc/Bcc, attachment filenames, read flags, folders, conversation
threads, and Outlook deep links are not captured in this version.

## Separate Notion destination and secure configuration (after approval)

Create a dedicated email table, with the following exact property names/types:

| Property | Notion type |
| --- | --- |
| Subject | Title |
| Email ID | Text (rich text API) |
| Mailbox | Text |
| From | Text |
| To | Text |
| Sent | Date |
| Coverage | Text |

Use a dedicated Notion integration with read/insert access to this email database.
Give Tara's intended reader connection access separately if necessary. The bridge
validates this schema and rejects task-like destinations with `Charles ID`,
`Category`, or `Done`. If `NOTION_DATABASE_ID` is supplied, it also rejects that
parent database explicitly. It never creates or alters schemas automatically.

Configure `EMAIL_NOTION_TOKEN` and `EMAIL_NOTION_DATA_SOURCE_ID` in the helper
process environment using an approved secret manager or private terminal prompt.
Do not enter the Notion token in the extension, a page script, command-line
arguments, a committed file, or chat. No credentials are supplied with this code,
and the bridge deliberately does not load Tara's `.env`. The existing task-board
token is not implicitly reused.

Use the actual **data source ID**, not the database/page ID. This client pins
Notion API `2025-09-03` and uses its [data source API](https://developers.notion.com/reference/query-a-data-source),
independently of Tara's older task client. The [Notion migration guide](https://developers.notion.com/guides/get-started/upgrade-guide-2025-09-03)
explains the distinction. Obtain the ID through an approved Notion setup workflow.

Once credentials and destination access are approved, restart with the same
mailbox label and `--live`. Reconnect with the new session code, preview the exports,
review the displayed mailbox and destination ID, then check the confirmation box
and click **Sync reviewed messages to Notion**. Keep the tab and helper open.
The body is written as plain-text paragraphs in each page, with metadata in the
properties above. Untrusted strings are displayed with `textContent`, never HTML.

## Deduplication, failures, and recovery

Identity is SHA-256 of the configured mailbox label plus the exported Message-ID,
scoped locally to the destination. Message-ID values are case-preserved. Conflicting
copies of the same ID in one batch are rejected. Successfully imported messages
are immutable snapshots: reselecting that ID does not update changed text, edited
Notion pages, or restore pages later deleted in Notion. Rebuilding/deleting a
mirror requires deliberate reconciliation; do not casually reset its state.

`data/email-bridge/checkpoints.sqlite3` stores IDs, page IDs, per-message states,
and the last complete batch's timestamp/count/date bounds. It stores no bodies or
Notion tokens. The directory is gitignored and new files are private to the OS
user. Local EML exports and browser memory still contain email; handle/delete them
according to the user's policy. No HTTP access logs or message-content logs are
emitted. This is a local single-user helper, not a public service.

A create checkpoint is committed **before** the Notion request. Every page create
includes all body blocks in one request. On timeout/crash/API failure, the entry
remains `uncertain`; on retry the bridge searches Notion by Email ID before doing
anything else. A recovered page is marked done without another create. If the ID
cannot be found, the bridge stops instead of guessing whether creation happened.
This deliberately favors avoiding duplicates over automatic recovery. Retry later
to allow query visibility; if still unresolved, an operator must check the exact
Email ID in Notion and determine whether it is safe to reset that checkpoint.
There is no automatic unsafe reset control. Do not delete the checkpoint file to
make an error disappear. Keep a single helper/store for each mirror; multiple
machines are not coordinated and Notion has no unique constraint on Email ID.

Re-select the same exports and manually retry after network errors or throttling;
wait as appropriate for the reported API failure (no automatic retry loop). Earlier
successful entries are skipped. The prior complete batch's last-success status is
unchanged on a partial failure. `/status` reports done/uncertain counts for the
current mailbox/destination. Errors remain visible in the extension. Preview mode
uses a separate state scope and cannot mark a real sync successful.

## Local verification

```sh
python -m pytest tests/test_email_bridge.py -q
python -m pytest -q
node --check extensions/outlook-email/review.js
node --check extensions/outlook-email/background.js
node --test tests/test_email_extension.cjs tests/test_outlook_capture.cjs
```

Tests use synthetic EML and a fake Notion adapter. They cover MIME attachment
exclusion, unsupported exports, stable mailbox-scoped IDs, duplicates, partial
batches, restart recovery after a lost response, conservative uncertain outcomes,
origin/authentication checks, required destination confirmation, preview-only mode,
and Notion schema/payload shape. No production credentials are needed. The HTTP
test binds an ephemeral loopback port.

Still unverified: installed-extension/browser behavior, the organization's Outlook
export availability, live Notion permissions/schema and round trips, and reading
the resulting database via Tara's intended Notion connection. Those checks require
the approvals and access described above.

## Hidden local token entry and read-only preflight (added 2026-10-28)

The bridge now supports `--prompt-token` and `--check-only`. No real credential
was entered or tested while developing these flags. This is a user-owned Terminal
handoff, not a credential form in chat or a remote tool. Do not paste the token
into chat, tool arguments, command history, source files, or screenshots.

Before creating/configuring a Notion integration or granting it database access,
obtain explicit confirmation for that action. The proposed dedicated integration
needs read and insert content capabilities and access only to the separate
**Outlook Inbox** database. No task-board access, update/delete capability, or
workspace-wide grant is needed for this bridge. The connected ChatGPT Notion app
is not a credential for this local process.

After the grant/setup is approved and the user has obtained the token privately,
the user can run this in their own Terminal from the Tara project (replace only
the mailbox placeholder with the exact address used by the extension):

```sh
.venv/bin/python -m tara.email_bridge \
  --extension-id nohfennnkffjbgmhipaaacbemfbpihef \
  --mailbox 'YOUR_EXACT_OUTLOOK_ADDRESS' \
  --data-source-id dc3f962c-b057-457e-91b6-e7b1d94a6db2 \
  --prompt-token --check-only
```

The extension ID above was observed in the user's installed extension URL; confirm
it has not changed if the extension was removed/reinstalled. Do not uninstall the
extension or clear its storage to update it.

The prompt refuses noninteractive input and refuses any fallback that would echo
the secret. The token is held in process memory, is not placed into environment
variables by this path, and is not saved. The read-only check retrieves only the
configured data-source schema from Notion, closes the client, and exits before
starting a server or creating checkpoint files. It sends no email. A passing check
confirms readable schema/access, not insert capability or end-to-end sync.

When local bridge startup is approved, rerun the same command with `--live` instead
of `--check-only`. The helper performs the same preflight before listening only on
127.0.0.1:8766. The user enters the token again; nothing persists it. Its printed
session pairing code is a different, temporary local secret and belongs only in
the extension's pairing field. Starting the helper does not itself transmit mail;
keep the extension paused until the destination preparation and separate live-sync
approval are complete. Never send either token or pairing code back in chat.

The browser policy previously denied both Chrome's extension-management page and
extension-page observation. Do not use terminal/browser-profile access or another
UI surface to bypass those denials. Reloading the existing extension and reporting
non-sensitive status/counts are user handoff steps.
