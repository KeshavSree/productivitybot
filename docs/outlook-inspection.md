# Read-only Outlook structure inspection — 2026-10-26

Inspected the existing Outlook tab on the connected Mac through supported browser
DOM tools. No messages were clicked/opened, no scrolling/navigation was performed,
no extensions installed, no credentials read/configured, and nothing exported or
sent to Notion. Only structural results were returned; no message subjects, senders,
body text, opaque DOM IDs, or account addresses were copied into fixtures or files.

## Verified findings

- Actual origin: `https://outlook.cloud.microsoft`, pathname `/mail/`. The local
  extension's origin allowlists and declared content-script matches now include
  this domain. This changes local source only; nothing was installed or enabled.
- One message `listbox` containing ten rendered `option` rows. Rows were DIV
  elements with accessibility labels and DOM IDs. IDs were not extracted, and
  stability/meaning of those IDs is not established.
- No `a[href]` or `role=link` elements inside the message rows; no `/mail/` anchors
  anywhere in the inspected DOM. The proposed visible-link identity strategy
  therefore does not fit this inbox view. Do not fall back to subject/sender hashes
  or treat an opaque DOM ID as a verified message identifier.
- At least one row exposes `aria-posinset`/`aria-setsize` indicating a list much
  larger than the rendered rows. Other rows use zero hints. This is evidence of
  partial rendering, not proof that every message can be enumerated. Static list
  and ancestor dimensions did not expose an obvious larger scroll extent. No
  scrolling/loading behavior was tested.
- No message row selected (`aria-selected=true` count zero). No clearly selected
  test email was available, so no reading-pane/body inspection was performed.
- No mailbox email address was established from the navigation text or the
  account/profile-labelled controls checked. This is a limited negative result,
  not a claim that Outlook has no account UI or that the mailbox cannot be verified.

## Remaining blocker and next step

Pending user input, not a policy denial: the user must open the non-sensitive test
email they chose and identify its subject. Read-only inspection of that selected
message can then establish what the visible URL/body/account context exposes.
Do not open an unread or private message independently. This inspection scope has
already been approved; do not ask for the same blanket permission again.

A production adapter remains disabled. It still needs a demonstrated stable
per-message identifier, mailbox identity, body coverage, and a permitted discovery
strategy for unloaded recent messages. If those cannot be established from the
permitted UI, report the limitation instead of marking synthetic selectors verified.

## Follow-up: user accepted main-inbox summaries (supersedes body-test blocker)

The user no longer requires opening a test email. A second read-only inspection
confirmed, with message text withheld from results:

- All ten rendered rows matched sender display-name, subject, timestamp, and
  preview selectors. Two sender layout variants were observed and covered.
- Sender and timestamp spans have normal UI tooltip titles. Only timestamp tooltip
  text is captured by the summary adapter; no sender address identity is asserted.
- The selected folder's `.gtcPn` span reads the generic UI label “Inbox”. Its nearest
  ancestor group containing account email text exposed exactly one mailbox address.
  This supplies the scoped account check missing from the narrower first inspection.
- The page remained at `/mail/` with no query, and no message row selected. There
  were no mailbox mutations, message openings, or data exports.

Implemented selectors are `.ESO13 > span[title], .JBWmn > span[title]` (sender),
`.TtcXM` (subject), `.qq2gS` (timestamp), `.ASFJj` (preview), within the rendered
listbox options. These generated classes are evidence for the current layout only,
not a stable vendor API. Account, folder, and required-field checks fail closed.

The current blocker is now **approval for a local-preview installation test**, not
selection of a body-test message. No stable message ID was established. Summary
fingerprints have explicit merge/split limitations documented in the current
[summary-capture guide](outlook-automatic-capture.md).
