"""Authenticated Siri capture and add-only typed task intake."""

import hashlib
import hmac
import json
import logging
import os
import re
import time
from collections import deque
from dataclasses import dataclass

from aiohttp import web

from .calendar_capture import CalendarQueue
from .core import CaptureConflict, TaskService
from .parser import split_tasks

log = logging.getLogger(__name__)
MAX_TEXT = 4000
MAX_TASKS = 50
REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


@dataclass(frozen=True)
class CaptureConfig:
    token: str
    user_id: int
    mac_key_hash: str = ""

    def __post_init__(self):
        if len(self.token) < 32 or not self.token.isascii() or any(c.isspace() for c in self.token):
            raise ValueError("CAPTURE_TOKEN must contain at least 32 ASCII characters without whitespace")
        if self.mac_key_hash and not re.fullmatch(r"[0-9a-f]{64}", self.mac_key_hash):
            raise ValueError("MAC_CAPTURE_KEY_SHA256 must be a SHA-256 hex digest")
        if self.user_id <= 0:
            raise ValueError("CAPTURE_USER_ID must be a positive Discord user ID")

    @classmethod
    def from_env(cls):
        token = os.getenv("CAPTURE_TOKEN", "").strip()
        user_id = os.getenv("CAPTURE_USER_ID", "").strip()
        if not token and not user_id:
            return None
        if not token or not user_id:
            raise ValueError("Set both CAPTURE_TOKEN and CAPTURE_USER_ID to enable phone capture")
        config = cls(token, int(user_id), os.getenv("MAC_CAPTURE_KEY_SHA256", ""))
        allowed = {int(v) for v in os.getenv("ALLOWED_USER_IDS", "").replace(" ", "").split(",") if v}
        if allowed and config.user_id not in allowed:
            raise ValueError("CAPTURE_USER_ID must be included in ALLOWED_USER_IDS")
        return config


def create_app(service: TaskService, config: CaptureConfig | None = None) -> web.Application:
    # Requests commit locally and return promptly; the runtime owns remote sync.
    app = web.Application(client_max_size=16 * 1024)
    calendar = CalendarQueue(service.store, config.user_id) if config and config.mac_key_hash else None
    if calendar:
        app.cleanup_ctx.append(calendar.lifecycle)
    recent_requests: deque[float] = deque()

    def error(message: str, status: int):
        return web.json_response({"error": message}, status=status, headers={"Cache-Control": "no-store"})

    async def health(request):
        return web.json_response({"status": "ok", "capture_enabled": config is not None,
                                  "notion_configured": service.notion is not None})

    async def capture(request):
        if config is None:
            return error("Phone capture is not configured", 503)
        actual = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(actual, f"Bearer {config.token}".encode()):
            return error("Unauthorized", 401)
        return await handle_request(request, add_only=False)

    async def create_tasks(request):
        if config is None or not config.mac_key_hash:
            return error("Desktop task capture is not configured", 503)
        scheme, _, token = request.headers.get("Authorization", "").partition(" ")
        digest = hashlib.sha256(token.encode()).hexdigest()
        if scheme != "Bearer" or not hmac.compare_digest(digest, config.mac_key_hash):
            return error("Unauthorized", 401)
        return await handle_request(request, add_only=True)

    async def handle_request(request, *, add_only):
        now = time.monotonic()
        while recent_requests and recent_requests[0] <= now - 60:
            recent_requests.popleft()
        if len(recent_requests) >= 30:
            response = error("Too many captures; try again in a minute", 429)
            response.headers["Retry-After"] = "60"
            return response
        recent_requests.append(now)
        if request.content_type != "application/json":
            return error("Use Content-Type: application/json", 415)
        try:
            body = await request.json()
        except web.HTTPRequestEntityTooLarge:
            return error("Request body is too large", 413)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return error("Invalid JSON", 400)
        if add_only and isinstance(body, dict) and body.get("kind") == "calendar":
            request_id = body.get("request_id")
            if set(body) != {"kind", "event", "request_id"} or not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
                return error("Send a calendar event and a valid request_id", 400)
            try:
                replay = calendar.accept(request_id, body["event"])
            except ValueError as exc:
                return error(str(exc), 400)
            except FileExistsError as exc:
                return error(str(exc), 409)
            return web.json_response({"request_id": request_id, "action": "calendar_queued", "replayed": replay,
                                      "sync_status": "queued" if calendar.credentials.is_file() else "awaiting_google"},
                                     headers={"Cache-Control": "no-store"})
        if not isinstance(body, dict) or set(body) - {"text", "request_id"}:
            return error("Send an object containing text and request_id only", 400)
        text, request_id = body.get("text"), body.get("request_id")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            return error(f"text must contain 1–{MAX_TEXT} characters", 400)
        if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
            return error("request_id must contain 1–128 letters, digits, underscores or hyphens", 400)
        if len(split_tasks(text)) > MAX_TASKS:
            return error(f"Submit at most {MAX_TASKS} tasks per capture", 400)
        try:
            # A colon cannot occur in client request IDs. Keep the two credentials' receipts separate.
            if add_only:
                result = await service.handle_text(config.user_id, text, "mac:" + request_id,
                                                   sync=False, add_only=True)
            else:
                result = await service.handle_text(config.user_id, text, request_id, sync=False, speech=True)
        except CaptureConflict as exc:
            return error(str(exc), 409)
        except Exception:
            log.exception("Capture failed")
            return error("Capture failed; retry using the same request_id", 500)
        status = service.sync_status(result.tasks)
        if add_only:
            return web.json_response({"request_id": request_id, "action": result.action,
                                      "replayed": result.replayed, "sync_status": status},
                                     headers={"Cache-Control": "no-store"})
        message = result.message
        if status == "local_only":
            message += " Saved locally; Notion is not configured."
        return web.json_response({
            "request_id": request_id,
            "action": result.action,
            "message": message,
            "sync_status": status,
            "replayed": result.replayed,
            "capture_id": result.capture_id,
            "raw_text": result.raw_text,
            "corrected_text": result.corrected_text,
            "correction_status": result.correction_status,
            "tasks": [{"id": t.id, "content": t.content, "category": t.category, "done": t.done,
                       "due_date": t.due_date}
                      for t in result.tasks],
        }, headers={"Cache-Control": "no-store"})

    app.router.add_get("/health", health)
    app.router.add_post("/capture", capture)
    app.router.add_post("/text", create_tasks)
    return app
