"""Single-owner ChatGPT Work event source for full-video Reel analysis.

Discovery is public. A short-lived operator invite pairs one verified callback.
Only that callback receives per-job capabilities. There is no public queue listing.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import secrets
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import web

from .reel_events import callback_host, deliver, signing_key
from .reel_media import extract
from .reels import enrich_next

log = logging.getLogger(__name__)
EVENT = "reel.ready"
MCP = "/reels/mcp"
WEEK = 7 * 86400
SCHEMA = """
CREATE TABLE IF NOT EXISTS work_invite (slot INTEGER PRIMARY KEY CHECK(slot=1), hash TEXT, expires REAL);
CREATE TABLE IF NOT EXISTS work_sub (slot INTEGER PRIMARY KEY CHECK(slot=1), id TEXT, url TEXT, secret TEXT,
    feed TEXT, expires REAL, verified INTEGER DEFAULT 0, old_secret TEXT, rotated REAL);
CREATE TABLE IF NOT EXISTS work_download (id INTEGER NOT NULL, hash TEXT PRIMARY KEY, expires REAL);
CREATE TABLE IF NOT EXISTS work_video (id INTEGER PRIMARY KEY, ticket TEXT UNIQUE, sub TEXT, created REAL,
    attempts INTEGER DEFAULT 0, retry REAL DEFAULT 0, delivered INTEGER DEFAULT 0,
    opened INTEGER DEFAULT 0, downloaded INTEGER DEFAULT 0, completed INTEGER DEFAULT 0, title TEXT);
"""


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def schema(*fields):
    return {
        "type": "object",
        "properties": {k: {"type": "string"} for k in fields},
        "required": list(fields),
        "additionalProperties": False,
    }


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def issue_invite(db):
    db.executescript(SCHEMA)
    if db.execute("SELECT 1 FROM work_sub WHERE expires>?", (time.time(),)).fetchone():
        raise ValueError("An active Work subscription already exists")
    code = secrets.token_urlsafe(24)
    db.execute("INSERT OR REPLACE INTO work_invite VALUES(1,?,?)", (digest(code), time.time() + 1800))
    db.commit()
    return code


def approve(db, receipt):
    sub = db.execute(
        """SELECT s.id FROM work_sub s JOIN work_video v ON s.id=v.sub
                         WHERE s.expires>? AND v.id=0 AND v.completed=1""",
        (time.time(),),
    ).fetchone()
    if not sub or not secrets.compare_digest(receipt, digest("work-pair|" + sub[0])[:32]):
        raise ValueError("Receipt does not match the active Work chat's completed probe")
    db.execute("UPDATE work_sub SET verified=1 WHERE id=?", (sub[0],))
    db.commit()


class Work:
    def __init__(self, service, data, origin, owner, send=deliver):
        self.service, self.db, self.send = service, service.store.db, send
        self.origin = origin.rstrip("/")
        self.owner = int(owner)
        self.cache_lock = asyncio.Lock()
        self.last_prune = 0
        self.root = Path(data) / "reel-work"
        self.root.mkdir(mode=0o700, exist_ok=True)
        self.db.executescript(SCHEMA)
        self.pair_lock = asyncio.Lock()

    def install(self, app):
        app.router.add_post(MCP, self.rpc)
        app.router.add_get("/reels/video/{token}.mp4", self.media)

    def subscription(self):
        return self.db.execute("SELECT * FROM work_sub WHERE expires>?", (time.time(),)).fetchone()

    async def subscribe(self, params):
        delivery = params.get("delivery", {})
        if (
            params.get("name") != EVENT
            or delivery.get("mode") != "webhook"
            or set(params.get("arguments", {})) != {"feed"}
        ):
            raise ValueError("Invalid subscription")
        feed = digest(params["arguments"]["feed"])
        url, secret = delivery["url"], delivery["secret"]
        callback_host(url)
        signing_key(secret)
        ttl = params.get("ttlMs")
        if ttl is not None and (type(ttl) is not int or ttl < 1000):
            raise ValueError("Invalid expiration")
        async with self.pair_lock:
            sub = self.db.execute("SELECT * FROM work_sub WHERE slot=1").fetchone()
            refresh = sub and (sub["url"], sub["feed"]) == (url, feed) and sub["expires"] > time.time()
            if not refresh:
                invite = self.db.execute(
                    "SELECT hash FROM work_invite WHERE expires>?", (time.time(),)
                ).fetchone()
                if self.subscription() or not invite or not secrets.compare_digest(invite[0], feed):
                    raise ValueError("A fresh owner invite is required")
            sub_id = "sub_" + digest(feed + "|" + url)[:40]
            challenge = secrets.token_urlsafe(32)
            status = await self.send(
                url, secret, sub_id, secrets.token_hex(16), {"type": "verification", "challenge": challenge}
            )
            if not 200 <= status < 300:
                raise ValueError("Callback verification failed")
            expires = time.time() + min(WEEK, ttl / 1000 if ttl is not None else WEEK)
            with self.service.store.transaction():
                if not refresh:
                    self.db.execute("DELETE FROM work_video")
                if refresh and not self.subscription():
                    raise ValueError("Subscription expired during verification")
                if (
                    not refresh
                    and not self.db.execute(
                        "SELECT 1 FROM work_invite WHERE hash=? AND expires>?", (feed, time.time())
                    ).fetchone()
                ):
                    raise ValueError("Invite expired during verification")
                old_key = sub["secret"] if refresh and sub["secret"] != secret else None
                self.db.execute(
                    "INSERT OR REPLACE INTO work_sub VALUES(1,?,?,?,?,?,?,?,?)",
                    (
                        sub_id,
                        url,
                        secret,
                        feed,
                        expires,
                        sub["verified"] if refresh else 0,
                        old_key,
                        time.time() if old_key else None,
                    ),
                )
                self.db.execute("DELETE FROM work_invite")
            return {"id": sub_id, "refreshBefore": utc(expires), "cursor": None, "truncated": False}

    def ticket(self, value):
        sub = self.subscription()
        if not isinstance(value, str) or not sub:
            raise ValueError("Unavailable job")
        row = self.db.execute(
            "SELECT * FROM work_video WHERE ticket=? AND sub=?", (value, sub["id"])
        ).fetchone()
        if not row:
            raise ValueError("Unavailable job")
        return row

    async def tool(self, name, args):
        row = self.ticket(args["job"])
        task_id = row["id"]
        job = self.db.execute("SELECT * FROM reel_jobs WHERE task_id=?", (task_id,)).fetchone()
        task = self.service.store.get(task_id) if task_id else None
        if (
            task_id
            and not row["completed"]
            and (not task or not job or task.user_id != self.owner or task.done or task.content != job["url"])
        ):
            raise ValueError("Job no longer active")
        if name == "get_reel_video":
            if row["completed"] or (task_id and (not job or job["finished"])):
                raise ValueError("Job is closed")
            await self.ensure_video(task_id)
            self.ticket(args["job"])
            token = secrets.token_urlsafe(28)
            with self.service.store.transaction():
                self.db.execute(
                    "INSERT INTO work_download VALUES (?,?,?)", (task_id, digest(token), time.time() + 1800)
                )
                self.db.execute("UPDATE work_video SET opened=1 WHERE id=?", (task_id,))
            url = f"{self.origin}/reels/video/{token}.mp4"
            note = job["note"] if job else ""
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps({"mp4": url, "user_note": note, "connection_test": task_id == 0}),
                    },
                    {"type": "resource_link", "uri": url, "name": "reel.mp4", "mimeType": "video/mp4"},
                ]
            }
        if name != "finish_reel":
            raise ValueError("Unknown tool")
        title = args["title"].strip()
        visual, sound = args["visual"].strip(), args["sound"].strip()
        if not (row["downloaded"] and 0 < len(title) <= 160 and "\n" not in title and visual and sound):
            raise ValueError("Download and analyze the video and audio before submitting a title")
        if row["completed"]:
            if row["title"] != title:
                raise ValueError("A different title was already accepted")
            return self.accepted(row)
        if task_id == 0:
            truth = json.loads((self.root / "probe.json").read_text())
            if not all(
                answer.casefold() == " ".join(text.casefold().split()).strip(".")
                for answer, text in [(truth["visual"], visual), (truth["sound"], sound)]
            ):
                raise ValueError("The audiovisual check did not pass. Leave real cards queued.")
        elif not job or job["finished"] or job["title"]:
            raise ValueError("Job is closed")
        with self.service.store.transaction():
            if task_id != 0:
                self.db.execute("UPDATE reel_jobs SET title=?,next_try=0 WHERE task_id=?", (title, task_id))
            self.db.execute("UPDATE work_video SET completed=1,title=? WHERE id=?", (title, task_id))
            self.db.execute("DELETE FROM work_download WHERE id=?", (task_id,))
        if task_id:
            (self.root / f"{task_id}.mp4").unlink(missing_ok=True)
        return self.accepted(row)

    @staticmethod
    def accepted(row):
        message = (
            (
                "Connection test passed. Show this pairing receipt to the owner: "
                + digest("work-pair|" + row["sub"])[:32]
            )
            if row["id"] == 0
            else "Title accepted."
        )
        return {"content": [{"type": "text", "text": message}]}

    async def media(self, request):
        token = request.match_info["token"]
        sub = self.subscription()
        row = self.db.execute(
            """SELECT v.id FROM work_download d JOIN work_video v ON d.id=v.id
            WHERE d.hash=? AND d.expires>? AND v.sub=? AND v.completed=0""",
            (digest(token), time.time(), sub["id"] if sub else ""),
        ).fetchone()
        if not row:
            raise web.HTTPNotFound()
        path = self.root / f"{row[0]}.mp4"
        if not path.is_file():
            raise web.HTTPNotFound()
        if request.method == "GET":
            with self.service.store.transaction():
                self.db.execute("UPDATE work_video SET downloaded=1 WHERE id=?", (row[0],))
        return web.FileResponse(
            path,
            headers={
                "Content-Type": "video/mp4",
                "Cache-Control": "private, no-store",
                "Referrer-Policy": "no-referrer",
            },
        )

    async def rpc(self, request):
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        try:
            data = await request.json()
        except (ValueError, UnicodeError):
            raise web.HTTPBadRequest()
        if (
            not isinstance(data, dict)
            or data.get("jsonrpc") != "2.0"
            or not isinstance(data.get("method"), str)
        ):
            raise web.HTTPBadRequest()
        method, p = data["method"], data.get("params", {})
        out = {"jsonrpc": "2.0", "id": data.get("id")}
        if "id" not in data:
            return web.Response(status=202)
        try:
            if not isinstance(p, dict):
                raise ValueError("Invalid parameters")
            if method == "initialize":
                version = p.get("protocolVersion")
                out["result"] = {
                    "protocolVersion": (
                        version if version in ("2025-11-25", "2025-06-18", "2025-03-26") else "2025-06-18"
                    ),
                    "serverInfo": {"name": "tara-reels", "version": "1.0"},
                    "capabilities": {"tools": {}, "events": {}},
                }
            elif method == "ping":
                out["result"] = {}
            elif method == "events/list":
                out["result"] = {
                    "events": [
                        {
                            "name": EVENT,
                            "description": "A captured Reel is ready for audiovisual review.",
                            "delivery": ["webhook"],
                            "inputSchema": schema("feed"),
                            "payloadSchema": schema("job"),
                        }
                    ]
                }
            elif method == "events/subscribe":
                out["result"] = await self.subscribe(p)
            elif method == "events/unsubscribe":
                sub = self.subscription()
                if (
                    sub
                    and p.get("name") == EVENT
                    and sub["feed"] == digest(p["arguments"]["feed"])
                    and sub["url"] == p["delivery"]["url"]
                ):
                    with self.service.store.transaction():
                        self.db.execute("DELETE FROM work_sub")
                        self.db.execute("DELETE FROM work_video")
                        self.db.execute("DELETE FROM work_download")
                out["result"] = {}
            elif method == "tools/list":
                out["result"] = {
                    "tools": [
                        {
                            "name": "get_reel_video",
                            "description": "Get the full MP4 with its sound for this delivered job. Analyze the file. A play button or thumbnail alone is insufficient.",
                            "inputSchema": schema("job"),
                            "annotations": {"readOnlyHint": True, "openWorldHint": False},
                        },
                        {
                            "name": "finish_reel",
                            "description": "Submit one title for this job after observing the video and sound. Include a specific visual observation and an audible detail. In the connection test, supply only the exact number displayed mid-clip and the two words spoken near the end.",
                            "inputSchema": schema("job", "title", "visual", "sound"),
                            "annotations": {
                                "readOnlyHint": False,
                                "destructiveHint": False,
                                "idempotentHint": True,
                                "openWorldHint": False,
                            },
                        },
                    ]
                }
            elif method == "tools/call":
                out["result"] = await self.tool(p["name"], p["arguments"])
            else:
                out["error"] = {"code": -32601, "message": "Unknown method"}
        except (KeyError, ValueError, TypeError, AttributeError):
            out["error"] = {
                "code": -32602,
                "message": "Invalid or unavailable job, subscription, or audiovisual evidence",
            }
        except Exception as exc:
            log.warning("Work request deferred (%s)", type(exc).__name__)
            out["error"] = {"code": -32603, "message": "Temporarily unavailable"}
        return web.json_response(out, headers={"Cache-Control": "no-store"})

    async def ensure_video(self, task_id):
        path = self.root / f"{task_id}.mp4"
        async with self.cache_lock:
            if path.is_file():
                return
            job = self.db.execute("SELECT url FROM reel_jobs WHERE task_id=?", (task_id,)).fetchone()
            if not job:
                raise ValueError("Missing probe or job")
            files = sorted(
                (p for p in self.root.glob("*.mp4") if p.stem != "0"), key=lambda p: p.stat().st_mtime
            )
            if sum(p.stat().st_size for p in files) > 448 * 1024 * 1024:
                raise RuntimeError("Media cache is full")
            with tempfile.TemporaryDirectory(dir=self.root) as temp:
                result = await extract(
                    job[0], Path(temp), os.environ["TARA_REEL_DOWNLOADER"], os.environ["TARA_REEL_FFMPEG"]
                )
                result.replace(path)

    def prune(self, now):
        if now - self.last_prune < 900:
            return
        with self.service.store.transaction():
            self.db.execute("DELETE FROM work_download WHERE expires<?", (now,))
            self.db.execute("UPDATE work_sub SET old_secret=NULL WHERE rotated<?", (now - 300,))
        for path in self.root.glob("*.mp4"):
            if path.name != "0.mp4" and path.stat().st_mtime < now - 86400:
                path.unlink(missing_ok=True)
        self.last_prune = now

    async def step(self):
        self.prune(time.time())
        sub = self.subscription()
        if not sub:
            return False
        now = time.time()
        if sub["verified"]:
            with self.service.store.transaction():
                self.db.execute(
                    """INSERT OR IGNORE INTO work_video(id,ticket,sub,created)
                    SELECT j.task_id,lower(hex(randomblob(32))),?,? FROM reel_jobs j JOIN tasks t ON t.id=j.task_id
                    WHERE t.user_id=? AND j.finished=0 AND j.title IS NULL AND t.done=0 AND t.content=j.url AND t.notion_page_id IS NOT NULL""",
                    (sub["id"], now, self.owner),
                )
        elif (self.root / "0.mp4").is_file() and (self.root / "probe.json").is_file():
            with self.service.store.transaction():
                self.db.execute(
                    "INSERT OR IGNORE INTO work_video(id,ticket,sub,created) VALUES(0,?,?,?)",
                    (secrets.token_urlsafe(32), sub["id"], now),
                )
        row = self.db.execute(
            """SELECT v.* FROM work_video v WHERE v.sub=? AND v.completed=0 AND
            (v.id=0 OR EXISTS(SELECT 1 FROM reel_jobs j JOIN tasks t ON j.task_id=t.id
                WHERE j.task_id=v.id AND j.finished=0 AND t.done=0 AND t.content=j.url))
            AND v.delivered=0 AND v.retry<=? ORDER BY v.retry,v.id LIMIT 1""",
            (sub["id"], now),
        ).fetchone()
        if not row:
            return False
        task_id = row["id"]
        with self.service.store.transaction():
            self.db.execute(
                "UPDATE work_video SET attempts=attempts+1,retry=? WHERE id=?",
                (now + min(21600, 60 * 2 ** min(row["attempts"], 9)), task_id),
            )
        await self.ensure_video(task_id)
        current = self.subscription()
        if not current or current["id"] != sub["id"]:
            return False
        event_id = "reel_" + digest(sub["id"] + ":" + str(task_id))[:32]
        event = {
            "eventId": event_id,
            "timestamp": utc(row["created"]),
            "name": EVENT,
            "data": {"job": row["ticket"]},
        }
        keys = [current["secret"]]
        if current["old_secret"] and current["rotated"] > time.time() - 300:
            keys.append(current["old_secret"])
        status = await self.send(current["url"], keys, current["id"], event_id, event)
        with self.service.store.transaction():
            if 200 <= status < 300:
                self.db.execute(
                    "UPDATE work_video SET delivered=1 WHERE id=? AND sub=?", (task_id, sub["id"])
                )
            elif status == 410:
                self.db.execute("DELETE FROM work_sub WHERE id=?", (sub["id"],))
            elif status == 413:
                self.db.execute(
                    "UPDATE work_video SET delivered=-1 WHERE id=? AND sub=?", (task_id, sub["id"])
                )
        return True

    async def run(self):
        while True:
            try:
                if await enrich_next(self.service.store, self.service.notion) or await self.step():
                    continue
            except Exception as exc:
                log.warning("Reel Work delivery deferred (%s)", type(exc).__name__)
            await asyncio.sleep(5)


def main():
    parser = argparse.ArgumentParser(description="Create a 30-minute, single-use Work pairing invitation.")
    parser.add_argument("database", type=Path)
    parser.add_argument("--approve", metavar="RECEIPT")
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error("Existing Tara database required")
    with sqlite3.connect(args.database) as db:
        if args.approve:
            approve(db, args.approve)
        else:
            print(issue_invite(db))


if __name__ == "__main__":
    main()
