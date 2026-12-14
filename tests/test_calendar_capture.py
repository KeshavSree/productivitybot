import hashlib
import json

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from tara import calendar_capture as calendar
from tara.api import CaptureConfig, create_app
from tara.core import TaskService
from tara.store import Store

EVENT = {"title": "Lunch", "location": "Cafe", "start": "2026-12-02T12:00:00-05:00",
         "end": "2026-12-02T13:00:00-05:00", "timezone": "America/Indiana/Indianapolis"}


async def test_mac_calendar_route_auth_replay_and_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("TARA_CALENDAR_CREDENTIALS", str(tmp_path / "missing"))
    path = tmp_path / "db"
    cfg = CaptureConfig("p"*32, 1, hashlib.sha256(b"mac").hexdigest())
    body = {"kind": "calendar", "request_id": "one", "event": EVENT}
    for replay in (False, True):
        service = TaskService(Store(path), None)
        async with TestClient(TestServer(create_app(service, cfg))) as client:
            async def send(path="/text", key="mac", payload=body):
                return await client.post(path, json=payload, headers={"Authorization": "Bearer "+key})
            assert (await send(key=cfg.token)).status == 401
            assert (await send("/capture", cfg.token)).status == 400
            resp = await send()
            assert resp.status == 200
            assert await resp.json() == {"request_id": "one", "action": "calendar_queued",
                                         "replayed": replay, "sync_status": "awaiting_google"}
            assert (await send(payload={**body, "event": {**EVENT, "title": "changed"}})).status == 409
            assert not service.store.open_tasks(1)
        service.store.close()


@pytest.mark.parametrize("change", [{"timezone": "bad"}, {"title": ""}, {"attendees": ["x"]},
                                    {"end": EVENT["start"]}, {"end": "2026-12-03"}, {"start":"bad"}])
def test_reject_bad_event(change):
    with pytest.raises(ValueError):
        calendar.google_event({**EVENT, **change}, "id")


async def test_google_response_lost_then_retry(tmp_path, monkeypatch):
    creds = tmp_path / "credentials"
    creds.write_text(json.dumps(dict.fromkeys(("client_id", "client_secret", "refresh_token"), "fixture")))
    monkeypatch.setenv("TARA_CALENDAR_CREDENTIALS", str(creds))
    events = {}
    async def token(req):
        assert (await req.post())["grant_type"] == "refresh_token"
        return web.json_response({"access_token": "synthetic"})
    async def insert(req):
        assert req.headers["Authorization"] == "Bearer synthetic"
        body = await req.json()
        if body["id"] in events:
            return web.Response(status=409)
        events[body["id"]] = body
        return web.Response(status=503)
    async def get(req):
        return web.json_response(events[req.match_info["id"]])
    app = web.Application()
    app.router.add_post("/token", token)
    app.router.add_post("/events", insert)
    app.router.add_get("/events/{id}", get)
    async with TestClient(TestServer(app)) as client:
        monkeypatch.setattr(calendar, "TOKEN_URL", str(client.make_url("/token")))
        monkeypatch.setattr(calendar, "EVENTS", str(client.make_url("/events")))
        store = Store(tmp_path / "db")
        queue = calendar.CalendarQueue(store, 1)
        queue.accept("abc", {**EVENT, "start":"2026-12-01", "end":"2026-12-02"})
        assert await queue.deliver_one(client.session)
        assert store.db.execute("SELECT delivered, attempts FROM calendar_captures").fetchone()[:] == (0, 1)
        store.db.execute("UPDATE calendar_captures SET retry=0")
        store.db.commit()
        assert await queue.deliver_one(client.session)
        assert store.db.execute("SELECT delivered FROM calendar_captures").fetchone()[0] == 1
        assert len(events) == 1
        assert next(iter(events.values()))["start"] == {"date":"2026-12-01"}
        store.close()
