"""Durable, add-only Google Calendar delivery for the paired Mac."""
import asyncio
import hashlib
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiohttp

log = logging.getLogger(__name__)
EVENTS = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
TOKEN_URL = "https://oauth2.googleapis.com/token"


def google_event(event, event_id):
    if not isinstance(event, dict) or set(event) - {"title", "location", "start", "end", "timezone"}:
        raise ValueError("Invalid calendar event")
    title, location = event.get("title"), event.get("location")
    if not isinstance(title, str) or not title.strip() or len(title) > 4000:
        raise ValueError("Invalid event title")
    if location is not None and (not isinstance(location, str) or len(location) > 4000):
        raise ValueError("Invalid event location")
    start, end, zone = (event.get(key) for key in ("start", "end", "timezone"))
    if not all(isinstance(x, str) and 0 < len(x) < 128 for x in (start, end, zone)):
        raise ValueError("Invalid event dates or timezone")
    try:
        ZoneInfo(zone)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("Invalid timezone") from None
    if re.fullmatch(r"\d{4}-\d\d-\d\d", start):
        if not re.fullmatch(r"\d{4}-\d\d-\d\d", end) or date.fromisoformat(end) - date.fromisoformat(start) != timedelta(days=1):
            raise ValueError("Invalid all-day event")
        boundaries = [{"date": x} for x in (start, end)]
    else:
        pattern = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:Z|[+-]\d\d:\d\d)"
        if not all(re.fullmatch(pattern, x) for x in (start, end)):
            raise ValueError("Use timestamps with UTC offsets")
        if datetime.fromisoformat(end.replace("Z", "+00:00")) <= datetime.fromisoformat(start.replace("Z", "+00:00")):
            raise ValueError("End must follow start")
        boundaries = [{"dateTime": x, "timeZone": zone} for x in (start, end)]
    result = {"id": event_id, "summary": title.strip(), "start": boundaries[0], "end": boundaries[1],
              "extendedProperties": {"private": {"taraCapture": event_id}}}
    if location:
        result["location"] = location
    return result


async def insert_event(session, credentials, event):
    async with session.post(TOKEN_URL, data={
        "grant_type": "refresh_token", **{k: credentials[k] for k in ("client_id", "client_secret", "refresh_token")}
    }, allow_redirects=False) as resp:
        resp.raise_for_status()
        token = (await resp.json())["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    async with session.post(EVENTS, headers=headers, json=event, allow_redirects=False) as resp:
        if resp.status in (200, 201):
            if (await resp.json()).get("id") != event["id"]:
                raise ValueError("Unexpected event ID")
            return
        if resp.status != 409:
            raise RuntimeError(f"Google Calendar HTTP {resp.status}")
    # A timeout after Google's commit can cause a duplicate-ID response on retry.
    async with session.get(EVENTS + "/" + event["id"], headers=headers, allow_redirects=False) as resp:
        resp.raise_for_status()
        existing = await resp.json()
        if existing.get("extendedProperties", {}).get("private", {}).get("taraCapture") != event["id"]:
            raise ValueError("Calendar event identity mismatch")


class CalendarQueue:
    def __init__(self, store, user):
        self.store = store
        self.user = user
        self.credentials = Path(os.environ.get("TARA_CALENDAR_CREDENTIALS", "/etc/tara/google-calendar.json"))
        self.ready = asyncio.Event()
        store.db.execute("""CREATE TABLE IF NOT EXISTS calendar_captures (
            id TEXT PRIMARY KEY, body TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0,
            attempts INTEGER NOT NULL DEFAULT 0, retry REAL NOT NULL DEFAULT 0)""")

    def accept(self, request_id, event):
        event_id = hashlib.sha256(f"tara-calendar:{self.user}:{request_id}".encode()).hexdigest()
        body = json.dumps(google_event(event, event_id), sort_keys=True)
        with self.store.transaction():
            row = self.store.db.execute("SELECT body FROM calendar_captures WHERE id=?", (event_id,)).fetchone()
            if row and row[0] != body:
                raise FileExistsError("Request ID was already used for a different event")
            if not row:
                self.store.db.execute("INSERT INTO calendar_captures(id,body) VALUES (?,?)", (event_id, body))
        self.ready.set()
        return bool(row)

    async def deliver_one(self, session):
        row = self.store.db.execute(
            "SELECT id,body,attempts FROM calendar_captures WHERE delivered=0 AND retry<=? ORDER BY retry,rowid LIMIT 1",
            (time.time(),)).fetchone()
        if not row or not self.credentials.is_file():
            return False
        event_id, body, attempts = row
        try:
            credentials = json.loads(self.credentials.read_text())
            await insert_event(session, credentials, json.loads(body))
        except (OSError, KeyError, ValueError, RuntimeError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
            # Log only status/type. Calendar text and tokens never belong in logs.
            log.warning("Calendar delivery deferred (%s, status=%s)", type(exc).__name__, getattr(exc, "status", None))
            with self.store.transaction():
                self.store.db.execute("UPDATE calendar_captures SET attempts=attempts+1,retry=? WHERE id=?",
                                      (time.time()+min(3600, 15 * 2**min(attempts, 8)), event_id))
        else:
            with self.store.transaction():
                self.store.db.execute("UPDATE calendar_captures SET delivered=1 WHERE id=?", (event_id,))
        return True

    async def run(self):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as session:
            while True:
                self.ready.clear()
                if await self.deliver_one(session):
                    continue
                try:
                    await asyncio.wait_for(self.ready.wait(), timeout=30)
                except asyncio.TimeoutError:
                    pass

    async def lifecycle(self, app):
        task = asyncio.create_task(self.run(), name="calendar-delivery")
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
