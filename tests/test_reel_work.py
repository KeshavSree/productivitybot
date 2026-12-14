import base64
import json
from urllib.parse import urlsplit
from unittest.mock import AsyncMock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from tara.core import TaskService
from tara.notion import Notion, property_text
from tara.reel_events import callback_host, signing_key
from tara.reel_work import Work, approve, issue_invite
from tara.reels import enrich_next
from tara.store import Store
from test_core_and_notion import fake


async def test_delivery_probe_then_owner_jobs_restart_and_replay(fake, tmp_path):
    store = Store(tmp_path / "tasks.db")
    notion = Notion("secret")
    send = AsyncMock(return_value=200)
    service = TaskService(store, notion)
    await notion.create_board("synthetic")
    await service.add_from_text(1, "Try it https://www.instagram.com/reel/Abc/")
    await service.add_from_text(2, "https://www.instagram.com/reel/Other/")
    work = Work(service, tmp_path, "https://example.org", 1, send)
    (work.root / "0.mp4").write_bytes(b"synthetic test clip")
    (work.root / "probe.json").write_text(json.dumps({"visual": "39172", "sound": "apple pear"}))
    (work.root / "1.mp4").write_bytes(b"synthetic source video")
    app = web.Application()
    work.install(app)
    async with TestClient(TestServer(app)) as client:
        try:

            async def rpc(method, params):
                resp = await client.post(
                    "/reels/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
                )
                return await resp.json()

            params = {
                "name": "reel.ready",
                "arguments": {"feed": "bogus"},
                "delivery": {
                    "mode": "webhook",
                    "url": "https://receiver.example.org/callback/one",
                    "secret": "whsec_" + base64.b64encode(b"x" * 32).decode(),
                },
            }
            assert "error" in await rpc("events/subscribe", params)
            send.assert_not_awaited()
            params["arguments"]["feed"] = issue_invite(store.db)
            sub = (await rpc("events/subscribe", params))["result"]["id"]
            assert (await rpc("events/subscribe", params))["result"]["id"] == sub
            assert await work.step()
            probe = send.await_args.args[-1]["data"]["job"]
            assert not await work.step()
            with pytest.raises(ValueError):
                approve(store.db, "made up")

            async def download(job):
                result = (await rpc("tools/call", {"name": "get_reel_video", "arguments": {"job": job}}))[
                    "result"
                ]
                path = urlsplit(result["content"][1]["uri"]).path
                response = await client.get(path, headers={"Range": "bytes=0-8"})
                assert response.status == 206 and await response.read() == b"synthetic"
                return path

            path = await download(probe)
            args = {"job": probe, "title": "Test clip", "visual": "39172", "sound": "wrong"}

            async def finish():
                return await rpc("tools/call", {"name": "finish_reel", "arguments": args})

            assert "error" in await finish()
            args["sound"] = "apple pear"
            receipt = (await finish())["result"]["content"][0]["text"].split()[-1]
            assert not await work.step()
            approve(store.db, receipt)
            assert (await client.get(path)).status == 404
            send.return_value = 503
            assert await work.step()
            first_event = send.await_args.args[-1]
            assert not await work.step()
            with store.transaction():
                store.db.execute("UPDATE work_video SET retry=0 WHERE id=1")
            send.return_value = 200
            assert await Work(service, tmp_path, "https://example.org", 1, send).step()
            assert first_event == send.await_args.args[-1]
            job = first_event["data"]["job"]
            await download(job)
            args = {"job": job, "title": "Try the new recipe", "visual": "mixing", "sound": "sizzling"}
            assert "result" in await finish() and "result" in await finish()
            assert await enrich_next(store, notion)
            assert property_text(fake.pages["page1"]["properties"], "Task", "title") == args["title"]
            assert not await work.step()
            assert store.db.execute("SELECT COUNT(*) FROM work_video WHERE id=2").fetchone()[0] == 0
            assert "result" in await rpc("events/unsubscribe", params)
            assert "error" in await finish()
        finally:
            await notion.close()
            store.close()


@pytest.mark.parametrize("url", ["http://localhost/hook", "https://127.0.0.1/a", "https://user@a.example/"])
def test_callback_requires_public_https_host(url):
    with pytest.raises(ValueError):
        callback_host(url)


def test_signing_key_length():
    with pytest.raises(ValueError):
        signing_key("whsec_" + base64.b64encode(b"x").decode())
