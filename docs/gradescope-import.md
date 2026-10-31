# Live status — October 29, 2026

Automatic import enabled on Lightsail for Fall 2026 CS 373, mapped to existing
CS 373 task category. Polls at startup and every 900 seconds. Nonsecret config:
/var/lib/tara/gradescope/config.json; systemd override: gradescope.conf.
Private session is owned by tara, in a 0700 directory, saved 0600. Password not saved.
User approved persistent access and completed hidden email/password login.

Initial cutoff: 2026-10-29T04:00:00Z (midnight Indianapolis). Ten older assignments
skipped, two rows missing IDs and one identified row missing a deadline deferred.
Four upcoming tasks delivered; all four Date properties independently read back
through Notion connector and matched source timestamps. Repeat live fetch: zero
added, four existing, zero date changes. Task and date outboxes empty. HTTPS health ok.

Startup initially failed because /etc/tara was inaccessible to the service user;
configuration moved to private data directory, service restarted and recovered.
13 importer tests passed including initial cutoff and retained deadline updates;
6 secure-login tests and 2 installed-client parser tests passed previously.
Session expiry still requires private reauthentication. New terms/courses require
configuration; no automatic discovery of future course enrollments is enabled.
Failure status persists in SQLite; user-facing connection alerts remain unfinished.

## Earlier implementation notes (historical)

# Gradescope assignments and deadlines — local prototype

Deployed 2026-10-29 to Lightsail release f59d9f1-gradescope-v1, disabled pending account setup. No Gradescope session created or transferred. gradescopeapi==1.8.1 installed separately at /opt/tara/gradescope-venv; Tara runtime dependencies unchanged.
The optional worker is disabled unless GRADESCOPE_CONFIG is configured.

## Source choice

Use a separately approved/pinned `gradescopeapi==1.8.1` from
https://github.com/nyuoss/gradescope-api and https://pypi.org/project/gradescopeapi/.
PyPI wheel SHA256: 128e93ceadb04309fa1919d24c3dc388a6383e091c915c784ec30a64f867810e.
Installed 1.8.1 student parser inspected and executed against synthetic HTML only.
Two tests verify student endpoint fallback, regular versus late deadlines and DST
offsets. Exact isolated dependency versions are in config/gradescope-requirements.lock. It is unofficial, not a Gradescope-supported public API.

Its student parser reads due-date datetime attributes and distinguishes ordinary
from late deadlines. This replaces navkul/gradescope-cli, which omitted deadlines.
The upstream login helper passes credentials as URL parameters: DO NOT use it.
A secure account connection flow remains a release prerequisite. Never put a
password in chat, argv, logs, URLs, or persisted configuration. Do not extract
cookies from the user's browser or bypass SSO/MFA. Do not accept account terms.

## Runtime

Tara's own read-only CLI script (`scripts/gradescope_snapshot.py`) fetches selected
courses through the library and emits assignment ID/title/due_date only. The wrapper
requires a private Netscape cookie jar and restricts requests to GET on the exact
Gradescope HTTPS origin. Redirects/authentication/layout failures abort the snapshot.
Grades, submission contents and feedback are not imported. Refreshed cookies are
saved atomically with private file mode; session provisioning is not implemented.

Worker polls at startup and every 900 seconds, retrying failures automatically.
No recurring buttons, extension, or user-managed Terminal. Session expiry may need
reauthentication: do not promise indefinite unattended access before testing Purdue.

Use the existing categorized Notion board, its Date property, and Tara's existing
retry outbox. Task + course/assignment mapping commit atomically. Deduplication is
account/course/assignment ID, never title or row index. Deleted tasks are not
recreated. Titles/categories/completion are preserved. Deadline changes update
unfinished tasks only while their date remains importer-managed; detecting a manual
date edit permanently stops automatic date replacement for that task.

Timezone-aware deadlines normalize to UTC without losing time. Late cutoff is not
substituted for ordinary due date. Missing ID/deadline rows are counted and deferred,
not silently imported without a date. Naive or malformed dates fail the snapshot.
A future fetch can import deferred rows after a valid deadline becomes available.
Student extensions and timezone accuracy require live comparison before deployment.

Configuration (nonsecret JSON, no sample real account): account label, existing
Tara user_id, courses mapping numeric course IDs to existing Notion categories,
absolute session_file path, optional interval (minimum300 seconds), optional python
interpreter path. Default interpreter is Tara's Python. Scope courses/term/history
before activation: prototype currently imports every identified dated assignment
in configured courses, including old/submitted work, and does not infer Done.

## Pending release steps and permissions

1. Local client approval and synthetic parser validation completed. AWS browser SSH
   deployment completed after user sign-in. Source SHA256 matched tested local files;
   compile/import and pip check passed. Restarted Tara and verified HTTPS health
   status=ok, capture_enabled=true, notion_configured=true. Prior release retained.
2. Establish a secure user-controlled login flow; user must approve persistent
   Gradescope access. Never use the insecure upstream credential helper. No secure
   session entry UI is currently ready. No credentials should be requested in chat.
3. Verify selected courses, mapping, initial history cutoff, actual student deadline
   timestamps and extensions. Add a useful connection-failure notification before
   enabling production; prototype currently persists generic status and logs it.
4. User requested deployment. Persistent Gradescope session storage on Lightsail
   still requires a concrete secure provisioning flow and approval before activation.
   No new Notion grant is expected.
   Preserve Outlook service, credentials, queue and current task data.

## Checks

Prior focused run: 53 Python tests passed (Gradescope, email, capture, runtime).
35 Outlook JavaScript tests previously passed, unchanged by this importer.
The existing broader core/Notion suite had seven failures because its fake schema
omits Date.type, and was interrupted after stalling. No full-suite pass claimed.
Latest validation: 12 importer tests, 2 installed-client parser tests and 2 runtime tests passed. Runtime tests required local listener permission. No live Gradescope data tested.
Synthetic tests do not establish real Gradescope login or current account-page compatibility.
