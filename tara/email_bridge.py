"""Opt-in local EML export bridge. Never started by the Tara worker."""
import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from pathlib import Path
from uuid import UUID
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

MAX_FILE = 5 * 1024 * 1024
MAX_BODY = 100_000
SCHEMA = {"Subject": "title", "Email ID": "rich_text", "Mailbox": "rich_text",
          "From": "rich_text", "To": "rich_text", "Sent": "date",
          "Coverage": "rich_text", "First seen": "date", "First seen source": "rich_text"}
COVERAGE = "Selected EML exports only; plain-text MIME part; attachments excluded"
VISIBLE_COVERAGE = "Rendered message rows only; visible text/snippets; full bodies and unloaded messages not verified"
SUMMARY_COVERAGE = "Partial inbox-summary snapshots from rendered rows in the current view; heuristic deduplication, no stable message ID; no full bodies or unloaded messages"


def parse_summary(item, mailbox):
    if not isinstance(item, dict) or item.get("kind") != "summary":
        raise ValueError("Invalid summary snapshot")
    for key, limit in (("subject", 2000), ("sender", 2000), ("body", 10000), ("visibleTime", 500), ("timeDetail", 500)):
        if not isinstance(item.get(key), str) or len(item[key]) > limit:
            raise ValueError("Invalid summary field")
    if not item["subject"] or not item["sender"]:
        raise ValueError("Sender and subject required")
    canonical = json.dumps([item["sender"], item["subject"], item["timeDetail"] or item["visibleTime"], item["body"]],
                           ensure_ascii=False, separators=(",", ":"))
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    if item.get("source", "summary:" + fingerprint) != "summary:" + fingerprint:
        raise ValueError("Summary fingerprint mismatch")
    key = hashlib.sha256((mailbox + "\0summary-v1\0" + canonical).encode()).hexdigest()
    body = ("Partial inbox summary (not a full message)\n"
            f"Displayed time: {item['visibleTime'] or 'not available'}\n"
            f"Time tooltip: {item['timeDetail'] or 'not available'}\n\n"
            f"Preview:\n{item['body']}")
    return {"id": key, "mailbox": mailbox, "subject": item["subject"], "sender": item["sender"],
            "to": "", "sent": None, "body": body, "coverage": SUMMARY_COVERAGE}


def parse_visible(item, mailbox):
    if not isinstance(item, dict):
        raise ValueError("Invalid visible message")
    for key, limit in (("source", 4000), ("subject", 2000), ("sender", 2000), ("body", 10000)):
        if not isinstance(item.get(key), str) or len(item[key]) > limit:
            raise ValueError("Invalid visible message field")
    source = urlsplit(item["source"])
    if (source.scheme != "https" or source.netloc not in
            {"outlook.office.com", "outlook.office365.com", "outlook.live.com", "outlook.cloud.microsoft"}
            or not source.path.startswith("/mail/") or source.query or source.fragment):
        raise ValueError("Source must be a verified Outlook message link without query tokens")
    key = hashlib.sha256((mailbox + "\0visible\0" + item["source"]).encode()).hexdigest()
    return {"id": key, "mailbox": mailbox, "subject": item["subject"],
            "sender": item["sender"], "to": "", "sent": None,
            "body": item["body"], "coverage": VISIBLE_COVERAGE}


def parse_eml(raw: bytes, mailbox: str) -> dict:
    if not raw or len(raw) > MAX_FILE:
        raise ValueError("Each EML must be nonempty and at most 5 MiB")
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    mid = str(msg.get("Message-ID", "")).strip()
    if not re.fullmatch(r"<[^<>\s]+@[^<>\s]+>", mid):
        raise ValueError("EML needs a valid Message-ID for stable deduplication")
    if len(msg.get_all("Message-ID", [])) != 1:
        raise ValueError("Ambiguous Message-ID")
    part = msg.get_body(preferencelist=("plain",))
    if part is None or part.get_content_disposition() == "attachment":
        raise ValueError("No plain-text body; HTML-only/encrypted messages are unsupported")
    body = part.get_content()
    if not isinstance(body, str) or len(body) > MAX_BODY:
        raise ValueError("Plain-text body exceeds 100,000 characters")
    if len(json.dumps(body).encode()) > 350_000:
        raise ValueError("Encoded plain-text body exceeds the supported request size")
    if msg.defects or part.defects:
        raise ValueError("Malformed MIME export; re-export the message")
    values = {key: str(msg.get(header, "")) for key, header in
              (("subject", "Subject"), ("sender", "From"), ("to", "To"))}
    if any(len(v) > 2000 for v in values.values()):
        raise ValueError("Message headers exceed supported length")
    sent = None
    try:
        date = parsedate_to_datetime(str(msg.get("Date", "")))
        if date.tzinfo:
            sent = date.astimezone(timezone.utc).isoformat()
    except (ValueError, TypeError, OverflowError):
        pass
    key = hashlib.sha256((mailbox + "\0" + mid).encode()).hexdigest()
    return {"id": key, "mailbox": mailbox, "message_id": mid, **values,
            "body": body, "sent": sent, "coverage": COVERAGE}


def rich(value):
    return [{"type": "text", "text": {"content": value}}] if value else []


class EmailNotion:
    """Separate data-source client; does not inherit task-board mutations."""
    def __init__(self, token, source, task_database=""):
        self.token, self.source, self.task_database = token, source, task_database
        self.session = None

    async def request(self, method, path, payload=None):
        if self.session is None:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30), headers={
                    "Authorization": f"Bearer {self.token}",
                    "Notion-Version": "2025-09-03"})
        async with self.session.request(method, "https://api.notion.com/v1" + path,
                                        json=payload, allow_redirects=False) as response:
            if response.status >= 300:
                # Do not log API response bodies, credentials, or message text.
                raise RuntimeError(f"Notion HTTP {response.status}; retry manually later")
            return await response.json()

    async def validate(self):
        source = await self.request("GET", f"/data_sources/{self.source}")
        parent = source.get("parent", {}).get("database_id", "")
        if self.task_database and parent.replace("-", "") == self.task_database.replace("-", ""):
            raise ValueError("Email destination must be separate from Tara's task board")
        props = source.get("properties", {})
        if "Charles ID" in props or "Category" in props or "Done" in props:
            raise ValueError("Destination resembles the task board; use a separate email database")
        if any(props.get(name, {}).get("type") != kind for name, kind in SCHEMA.items()):
            raise ValueError("Email database schema mismatch; see setup guide")

    async def find(self, key):
        result = await self.request("POST", f"/data_sources/{self.source}/query", {
            "filter": {"property": "Email ID", "rich_text": {"equals": key}}, "page_size": 2})
        if len(result["results"]) > 1 or result.get("has_more"):
            raise ValueError("Duplicate Email ID in Notion; resolve manually")
        return result["results"][0]["id"] if result["results"] else None

    async def create(self, msg):
        properties = {"Subject": {"title": rich(msg["subject"] or "(No subject)")},
                      "Sent": {"date": {"start": msg["sent"]} if msg["sent"] else None}}
        if 'first_seen' in msg:
            properties['First seen'] = {'date': {'start': msg['first_seen']} if msg['first_seen'] else None}
            properties['First seen source'] = {'rich_text': rich(msg['first_seen_source'])}
        for name, key in (("Email ID", "id"), ("Mailbox", "mailbox"),
                          ("From", "sender"), ("To", "to"), ("Coverage", "coverage")):
            properties[name] = {"rich_text": rich(msg[key])}
        # One create request includes every body block; no append retry duplicates.
        blocks = [{"object": "block", "type": "paragraph", "paragraph": {
            "rich_text": rich(msg["body"][i:i + 1000])}}
            for i in range(0, len(msg["body"]), 1000)]
        result = await self.request("POST", "/pages", {
            "parent": {"type": "data_source_id", "data_source_id": self.source},
            "properties": properties, "children": blocks})
        return result["id"]

    async def close(self):
        if self.session:
            await self.session.close()
            self.session = None


class Mirror:
    def __init__(self, path, destination, mailbox, notion=None):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS messages (scope TEXT, id TEXT, state TEXT, page TEXT, PRIMARY KEY(scope,id))")
        self.db.execute("CREATE TABLE IF NOT EXISTS status (scope TEXT PRIMARY KEY, value TEXT)")
        self.scope = destination + ":" + mailbox
        self.mailbox, self.destination, self.notion = mailbox, destination, notion
        self.lock = asyncio.Lock()

    def status(self):
        row = self.db.execute("SELECT value FROM status WHERE scope=?", (self.scope,)).fetchone()
        counts = dict(self.db.execute("SELECT state, count(*) FROM messages WHERE scope=? GROUP BY state", (self.scope,)))
        return {"mailbox": self.mailbox, "destination": self.destination,
                "live_enabled": self.notion is not None,
                "coverage": "Selected exports or observed visible rows only; never an inbox completeness watermark",
                "last_successful_sync": json.loads(row[0]) if row else None, "checkpoints": counts}

    def save(self, key, state, page=None):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO messages VALUES(?,?,?,?)", (self.scope, key, state, page))

    async def sync(self, messages):
        if self.notion is None:
            raise ValueError("Preview mode; live sync is not configured")
        async with self.lock:
            await self.notion.validate()
            completed = 0
            for msg in messages:
                row = self.db.execute("SELECT state,page FROM messages WHERE scope=? AND id=?", (self.scope, msg["id"])).fetchone()
                if row and row[0] == "done":
                    completed += 1
                    continue
                page = await self.notion.find(msg["id"])
                if not page:
                    if row and row[0] == "uncertain":
                        raise ValueError("Uncertain create not found yet. Retry reconciliation later; do not clear checkpoint without checking Notion")
                    # Persist before request. A crash/timeout cannot trigger a blind second create.
                    self.save(msg["id"], "uncertain")
                    page = await self.notion.create(msg)
                self.save(msg["id"], "done", page)
                completed += 1
            dates = sorted(m["sent"] for m in messages if m["sent"])
            success = {"at": datetime.now(timezone.utc).isoformat(), "selected_count": len(messages),
                       "completed_count": completed, "oldest_sent": dates[0] if dates else None,
                       "newest_sent": dates[-1] if dates else None,
                       "coverage": sorted({m["coverage"] for m in messages})}
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO status VALUES(?,?)", (self.scope, json.dumps(success)))
            return self.status()


def create_app(mirror, token, origin):
    @web.middleware
    async def guard(request, handler):
        if request.host != "127.0.0.1:8766" or request.headers.get("Origin") != origin:
            return web.json_response({"error": "Forbidden origin or host"}, status=403)
        headers = {"Access-Control-Allow-Origin": origin, "Vary": "Origin", "Cache-Control": "no-store"}
        if request.method == "OPTIONS":
            return web.Response(headers={**headers, "Access-Control-Allow-Headers": "Authorization, Content-Type",
                                         "Access-Control-Allow-Methods": "GET, POST, OPTIONS"})
        if not hmac.compare_digest(request.headers.get("Authorization", ""), "Bearer " + token):
            return web.json_response({"error": "Unauthorized"}, status=401, headers=headers)
        try:
            response = await handler(request)
        except ValueError as exc:
            response = web.json_response({"error": str(exc)}, status=400)
        except (TypeError, KeyError, UnicodeError):
            response = web.json_response({"error": "Invalid export/configuration. Check setup guide."}, status=400)
        except (RuntimeError, aiohttp.ClientError, asyncio.TimeoutError):
            response = web.json_response({"error": "Sync interrupted; retry the same exports later. Checkpoints retained."}, status=503)
        response.headers.update(headers)
        return response

    async def status(request):
        return web.json_response(mirror.status())

    async def batch(request):
        if request.content_type != "application/json":
            raise ValueError("JSON required")
        data = await request.json()
        if not isinstance(data, dict) or not isinstance(data.get("files"), list) or not 1 <= len(data["files"]) <= 20:
            raise ValueError("Choose 1–20 exports")
        messages = []
        for encoded in data["files"]:
            if not isinstance(encoded, str) or len(encoded) > MAX_FILE * 4 // 3 + 4:
                raise ValueError("Invalid file")
            messages.append(parse_eml(base64.b64decode(encoded, validate=True), mirror.mailbox))
        unique = {}
        for message in messages:
            if message["id"] in unique and unique[message["id"]] != message:
                raise ValueError("Conflicting exports have the same Message-ID; review separately")
            unique[message["id"]] = message
        messages = list(unique.values())
        if request.path == "/preview":
            return web.json_response({"messages": messages, "status": mirror.status()})
        if data.get("confirm_mailbox") != mirror.mailbox or data.get("confirm_destination") != mirror.destination:
            raise ValueError("Confirm mailbox and destination")
        return web.json_response(await mirror.sync(messages))

    async def visible_batch(request):
        if request.content_type != "application/json":
            raise ValueError("JSON required")
        data = await request.json()
        if not isinstance(data, dict) or not isinstance(data.get("messages"), list) or not 1 <= len(data["messages"]) <= 20:
            raise ValueError("Expected 1–20 observed messages")
        if data.get("confirm_mailbox") != mirror.mailbox or data.get("confirm_destination") != mirror.destination:
            raise ValueError("Approved mailbox/destination mismatch")
        parse = parse_summary if request.path == "/sync-summary" else parse_visible
        messages = [parse(item, mirror.mailbox) for item in data["messages"]]
        return web.json_response(await mirror.sync(messages))

    app = web.Application(middlewares=[guard], client_max_size=8 * 1024 * 1024)
    app.router.add_get("/status", status)
    app.router.add_post("/preview", batch)
    app.router.add_post("/sync", batch)
    app.router.add_post("/sync-visible", visible_batch)
    app.router.add_post("/sync-summary", visible_batch)
    app.router.add_route("OPTIONS", "/{path:.*}", status)

    async def cleanup(app):
        if mirror.notion:
            await mirror.notion.close()
        mirror.db.close()
    app.on_cleanup.append(cleanup)
    return app


def prompt_token():
    """User-owned terminal only: never fall back to echoed or piped input."""
    import getpass
    import sys
    import warnings
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise ValueError("Use your own interactive terminal for the hidden token prompt")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            token = getpass.getpass("Notion integration token (hidden; kept in memory only): ").strip()
        except getpass.GetPassWarning:
            raise ValueError("Hidden input is unavailable; refusing to echo the token") from None
    if not token:
        raise ValueError("No token entered")
    return token


async def check_destination(notion):
    try:
        await notion.validate()
    finally:
        await notion.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-id", required=True)
    parser.add_argument("--mailbox", required=True, help="Stable mailbox label; confirm before live use")
    parser.add_argument("--live", action="store_true", help="Enable writes using EMAIL_NOTION_* environment variables")
    parser.add_argument("--data-source-id", help="Non-secret email data source UUID; overrides EMAIL_NOTION_DATA_SOURCE_ID")
    parser.add_argument("--prompt-token", action="store_true", help="Read a token with hidden input in your own terminal; do not use chat or saved files")
    parser.add_argument("--check-only", action="store_true", help="Read-only Notion schema/access check; no server, checkpoint writes, or email transfer")
    args = parser.parse_args()
    if not re.fullmatch("[a-p]{32}", args.extension_id) or not 1 <= len(args.mailbox.strip()) <= 200:
        parser.error("Invalid extension ID or mailbox label")
    mailbox = args.mailbox.strip().casefold()
    destination = "preview-only"
    notion = None
    if args.prompt_token and not (args.live or args.check_only):
        parser.error("Use --prompt-token with --check-only or --live")
    if args.live or args.check_only:
        try:
            destination = str(UUID(args.data_source_id or os.environ["EMAIL_NOTION_DATA_SOURCE_ID"]))
            token = prompt_token() if args.prompt_token else os.environ["EMAIL_NOTION_TOKEN"]
            notion = EmailNotion(token, destination, os.getenv("NOTION_DATABASE_ID", ""))
            asyncio.run(check_destination(notion))
        except (Exception, KeyboardInterrupt):
            # No traceback or exception payload: callers must not leak secret input.
            parser.exit(1, "Read-only check failed or cancelled. Verify token access, destination/schema, and terminal support. No email sent.\n")
        print("Read-only schema/access check passed. Insert capability and live email sync remain untested.", flush=True)
        if args.check_only:
            return
    os.umask(0o077)
    directory = Path("data/email-bridge")
    directory.mkdir(parents=True, exist_ok=True)
    # One process per checkpoint store, including crash recovery; POSIX local helper.
    import fcntl
    lockfile = (directory / "bridge.lock").open("w")
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
    mirror = Mirror(directory / "checkpoints.sqlite3", destination, mailbox, notion)
    token = secrets.token_urlsafe(32)
    print("Session pairing code (keep private; changes on restart):", token, flush=True)
    web.run_app(create_app(mirror, token, "chrome-extension://" + args.extension_id),
                host="127.0.0.1", port=8766, access_log=None)


if __name__ == "__main__":
    main()
