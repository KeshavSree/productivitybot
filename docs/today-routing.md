# Due-today routing

Deployed October 29, 2026 to Lightsail release f59d9f1-today-v1.
Tara's existing sync loop runs tara.today.route_today every approximately 30 seconds
and at startup. Pure Python + Notion API; no model, UI automation or scheduled chat.

Scope: existing task database, including tasks created directly in Notion. Unfinished,
unarchived tasks whose Date start falls on today's America/Indianapolis calendar
date are assigned Category Today. Date-only values retain their calendar date;
timezone-aware timestamps convert to Indianapolis, including DST. Invalid/missing
or timezone-naive timestamps are skipped. Completed tasks are preserved.

Only Category is patched. A candidate is fetched again before patching to reduce
stale edits (Notion provides no conditional write, so concurrent edits can still
race). Local pending edits finish first. Local category mirrors successful remote
routing without training the classifier or overwriting dates/completion. Paginated
queries cover all pages. Failures retry next cycle; successful repeated scans are
idempotent. Moving tasks back out after their due date is not implemented/requested.

Validation: 11 routing tests + 13 Gradescope tests + 2 runtime tests passed.
Checks cover midnight, DST, date-only, malformed values, pagination, completed-task
recheck, pending local edits, lost-response retry and repeat-run idempotence.
Deployed files hash-match local code; HTTPS health recovered after restart.
Read-only Notion verification found the current due-today task CS 211 homework in
Today, with no eligible task left in a different category. No test rows created.
