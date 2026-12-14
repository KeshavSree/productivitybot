# Calendar capture

Press **Control–Shift–Space** to open the bar. Press the same shortcut again to switch between task and calendar modes while keeping the draft. Escape or a click outside dismisses the bar. Read the preview and press **Return** to queue the event. A new empty bar opens in task mode.

| Input | Result |
| --- | --- |
| Lunch @ noon @ Union | Next noon, one hour, at Union |
| Project demo tmr @ 3pm | Tomorrow, 3–4 pm |
| Career fair @ PMU @ Friday | All day on the upcoming Friday (today if Friday) |
| Lab @ 11am to 1pm @ Room 207 | Two hours, at Room 207 |

Dates include today, tmr, tomorrow, weekdays, YYYY-MM-DD, and M/D or M/D/YYYY. Times use am/pm or a 24-hour clock. With no date, a time already past rolls to tomorrow. The Mac resolves dates in its local timezone before storing an offline entry. The checkmark means saved locally. Lightsail accepts each event durably on the Mac-authenticated /text endpoint, then uses a stable Google event ID for retries. Calendar captures go to the connected account’s primary calendar.

## One-time Google connection

Enable the Google Calendar API in a Google Cloud project and create a **Desktop app** OAuth client. For an external app in Testing, Google generally limits refresh tokens for this scope to seven days. Use an appropriate production or internal consent configuration for ongoing use.

On the owner's Mac, use a Python environment with `google-auth-oauthlib` installed. Keep the downloaded client JSON and generated grant outside the checkout. The following opens Google's consent screen and writes a new owner-only credential file.

    python scripts/connect_google_calendar.py /private/path/desktop-client.json /private/path/calendar-grant.json

Transfer the grant over verified SSH. Install it as root at `/etc/tara/google-calendar.json` with mode 0600. Lightsail's `/etc/tara` directory is root-only. Use a systemd drop-in for `tara.service` so the worker gets a read-only copy of this one credential:

    [Service]
    LoadCredential=google-calendar.json:/etc/tara/google-calendar.json
    Environment=TARA_CALENDAR_CREDENTIALS=%d/google-calendar.json

Reload systemd and restart Tara after installing or replacing the grant. The requested calendar.events.owned scope permits reading and editing events on calendars the account owns. Tara creates events on primary and reads a single matching ID only to reconcile a retry. Pending events remain in SQLite until delivered. Revoke the grant through the Google account to disconnect.

[Google desktop OAuth](https://developers.google.com/identity/protocols/oauth2/native-app) · [Calendar event insertion](https://developers.google.com/workspace/calendar/api/v3/reference/events/insert)
