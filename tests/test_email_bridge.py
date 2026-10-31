import base64
import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from tara.email_bridge import EmailNotion, Mirror, SCHEMA, create_app, parse_eml

RAW = (Path(__file__).parent / "fixtures/email/plain.eml").read_bytes()
ORIGIN = "chrome-extension://" + "a" * 32


class FakeNotion:
    def __init__(self):
        self.pages = {}
        self.creates = 0
        self.fail_after_create = False
        self.fail_before_create = False

    async def validate(self):
        pass

    async def find(self, key):
        return self.pages.get(key)

    async def create(self, msg):
        self.creates += 1
        if self.fail_before_create:
            raise RuntimeError("connection failed")
        self.pages[msg["id"]] = "page-" + str(self.creates)
        if self.fail_after_create:
            raise RuntimeError("response lost")
        return self.pages[msg["id"]]

    async def close(self):
        pass


def test_parse_and_mailbox_scoped_identity():
    msg = parse_eml(RAW, "mailbox-a")
    assert msg["subject"] == "Synthetic planning note"
    assert msg["sent"] == "2026-10-25T12:00:00+00:00"
    assert msg["id"] == parse_eml(RAW.replace(b"\n", b"\r\n"), "mailbox-a")["id"]
    assert msg["id"] != parse_eml(RAW, "mailbox-b")["id"]


def test_attachments_excluded():
    raw = b'''Message-ID: <multipart@example.invalid>
MIME-Version: 1.0
Content-Type: multipart/mixed; boundary="x"

--x
Content-Type: text/plain

Visible body
--x
Content-Type: text/plain
Content-Disposition: attachment; filename="secret.txt"

ATTACHMENT_SECRET
--x--
'''
    msg = parse_eml(raw, "box")
    assert "Visible body" in msg["body"]
    assert "ATTACHMENT_SECRET" not in json.dumps(msg)


@pytest.mark.parametrize("raw", [b"", b"Subject: missing ID\n\nbody", RAW.replace(b"text/plain", b"text/html"),
                                  RAW.replace(b"synthetic-plan-1@example.invalid", b"invalid"),
                                  RAW + b"x" * 100_001])
def test_unsupported_exports_rejected(raw):
    with pytest.raises(ValueError):
        parse_eml(raw, "box")


async def test_dedup_and_success_checkpoint(tmp_path):
    notion = FakeNotion()
    mirror = Mirror(tmp_path / "db", "source", "box", notion)
    msg = parse_eml(RAW, "box")
    await mirror.sync([msg])
    await mirror.sync([msg])
    assert notion.creates == 1
    assert mirror.status()["checkpoints"] == {"done": 1}
    assert mirror.status()["last_successful_sync"]["completed_count"] == 1
    mirror.db.close()


async def test_lost_response_recovered_after_restart(tmp_path):
    notion = FakeNotion()
    notion.fail_after_create = True
    mirror = Mirror(tmp_path / "db", "source", "box", notion)
    msg = parse_eml(RAW, "box")
    with pytest.raises(RuntimeError):
        await mirror.sync([msg])
    assert mirror.status()["last_successful_sync"] is None
    mirror.db.close()
    mirror = Mirror(tmp_path / "db", "source", "box", notion)
    await mirror.sync([msg])
    assert notion.creates == 1
    assert mirror.status()["checkpoints"] == {"done": 1}
    mirror.db.close()


async def test_unknown_outcome_never_blindly_recreated(tmp_path):
    notion = FakeNotion()
    notion.fail_before_create = True
    mirror = Mirror(tmp_path / "db", "source", "box", notion)
    msg = parse_eml(RAW, "box")
    with pytest.raises(RuntimeError):
        await mirror.sync([msg])
    with pytest.raises(ValueError, match="Uncertain"):
        await mirror.sync([msg])
    assert notion.creates == 1
    assert mirror.status()["last_successful_sync"] is None
    mirror.db.close()


async def test_partial_batch_preserves_prior_success(tmp_path):
    notion = FakeNotion()
    mirror = Mirror(tmp_path / "db", "source", "box", notion)
    msg = parse_eml(RAW, "box")
    await mirror.sync([msg])
    prior = mirror.status()["last_successful_sync"]
    notion.fail_after_create = True
    msg2 = parse_eml(RAW.replace(b"plan-1", b"plan-2"), "box")
    with pytest.raises(RuntimeError):
        await mirror.sync([msg, msg2])
    assert mirror.status()["last_successful_sync"] == prior
    await mirror.sync([msg, msg2])
    assert notion.creates == 2
    mirror.db.close()


async def test_bridge_guard_preview_and_confirmation(tmp_path):
    notion = FakeNotion()
    mirror = Mirror(tmp_path / "db", "source", "box", notion)
    headers = {"Host": "127.0.0.1:8766", "Origin": ORIGIN, "Authorization": "Bearer session"}
    async with TestClient(TestServer(create_app(mirror, "session", ORIGIN))) as client:
        assert (await client.get("/status")).status == 403
        assert (await client.get("/status", headers={**headers, "Origin": "https://evil.invalid"})).status == 403
        assert (await client.get("/status", headers={**headers, "Authorization": "Bearer bad"})).status == 401
        preflight = await client.options("/preview", headers=headers)
        assert preflight.headers["Access-Control-Allow-Origin"] == ORIGIN
        payload = {"files": [base64.b64encode(RAW).decode()] * 2}
        result = await client.post("/preview", headers=headers, json=payload)
        assert result.status == 200
        assert len((await result.json())["messages"]) == 1
        assert notion.creates == 0
        assert (await client.post("/sync", headers=headers, json=payload)).status == 400
        payload.update(confirm_mailbox="box", confirm_destination="source")
        assert (await client.post("/sync", headers=headers, json=payload)).status == 200
        assert notion.creates == 1
        assert (await client.post("/preview", headers=headers, json={"files": ["@@"]})).status == 400


async def test_preview_mode_cannot_write(tmp_path):
    mirror = Mirror(tmp_path / "db", "preview-only", "box")
    with pytest.raises(ValueError, match="Preview mode"):
        await mirror.sync([parse_eml(RAW, "box")])
    mirror.db.close()


async def test_notion_schema_and_atomic_payload():
    notion = EmailNotion("unused", "source", "task-db")
    calls = []

    async def request(method, path, payload=None):
        calls.append((method, path, payload))
        if method == "GET":
            return {"parent": {"database_id": "email-db"}, "properties": {k: {"type": v} for k, v in SCHEMA.items()}}
        return {"id": "page"}
    notion.request = request
    await notion.validate()
    msg = parse_eml(RAW, "box")
    msg["body"] = "x" * 2500
    await notion.create(msg)
    payload = calls[-1][2]
    assert payload["parent"] == {"type": "data_source_id", "data_source_id": "source"}
    assert len(payload["children"]) == 3
    assert "".join(b["paragraph"]["rich_text"][0]["text"]["content"] for b in payload["children"]) == msg["body"]
    notion.task_database = "email-db"
    with pytest.raises(ValueError, match="separate"):
        await notion.validate()


def test_visible_identity_and_incomplete_coverage():
    from tara.email_bridge import parse_visible
    item = {"source": "https://outlook.office.com/mail/inbox/id/synthetic", "subject": "Test", "sender": "sender@example.invalid", "body": "snippet"}
    parsed = parse_visible(item, "box")
    assert "full bodies and unloaded messages not verified" in parsed["coverage"]
    assert parsed["sent"] is None
    assert parsed["id"] == parse_visible(item, "box")["id"]
    assert parsed["id"] != parse_visible(item, "other")["id"]
    for source in ("https://evil.invalid/mail/id/x", item["source"] + "?token=x"):
        with pytest.raises(ValueError):
            parse_visible({**item, "source": source}, "box")


async def test_visible_sync_route_and_repeated_observation(tmp_path):
    mirror = Mirror(tmp_path / "db", "source", "box", FakeNotion())
    notion = mirror.notion
    headers = {"Host": "127.0.0.1:8766", "Origin": ORIGIN, "Authorization": "Bearer session"}
    message = {"source": "https://outlook.office.com/mail/inbox/id/synthetic", "subject": "Test", "sender": "sender@example.invalid", "body": "snippet"}
    async with TestClient(TestServer(create_app(mirror, "session", ORIGIN))) as client:
        payload = {"messages": [message], "confirm_mailbox": "box", "confirm_destination": "wrong"}
        assert (await client.post("/sync-visible", headers=headers, json=payload)).status == 400
        payload["confirm_destination"] = "source"
        for _ in range(2):
            response = await client.post("/sync-visible", headers=headers, json=payload)
            assert response.status == 200
        assert notion.creates == 1
        assert "Rendered" in (await response.json())["last_successful_sync"]["coverage"][0]


def test_observed_outlook_cloud_origin_is_allowed():
    from tara.email_bridge import parse_visible
    item = {"source": "https://outlook.cloud.microsoft/mail/inbox/id/synthetic", "subject": "Synthetic", "sender": "sender@example.invalid", "body": "Synthetic snippet"}
    assert parse_visible(item, "box")["body"] == "Synthetic snippet"
    with pytest.raises(ValueError):
        parse_visible({**item, "source": "https://outlook.cloud.microsoft.evil.invalid/mail/id/x"}, "box")


SUMMARY = json.loads((Path(__file__).parent / "fixtures/email/summary.json").read_text())


def test_summary_fingerprint_and_timestamp_semantics():
    from tara.email_bridge import parse_summary
    msg = parse_summary(SUMMARY, "box")
    assert msg["sent"] is None  # Never invent a timezone/date from a display label.
    assert "Displayed time: Mon 10:00 AM" in msg["body"]
    assert "not a full message" in msg["body"]
    assert "no stable message ID" in msg["coverage"]
    assert msg["id"] == parse_summary({**SUMMARY, "visibleTime": "Yesterday"}, "box")["id"]
    assert msg["id"] != parse_summary(SUMMARY, "other")["id"]
    changed = {k: v for k, v in SUMMARY.items() if k != "source"}
    changed["body"] = "Updated preview"
    assert msg["id"] != parse_summary(changed, "box")["id"]
    with pytest.raises(ValueError, match="fingerprint"):
        parse_summary({**SUMMARY, "source": "summary:" + "0" * 64}, "box")


async def test_summary_sync_collision_and_retry_are_explicit(tmp_path):
    notion = FakeNotion()
    mirror = Mirror(tmp_path / "db", "source", "box", notion)
    headers = {"Host": "127.0.0.1:8766", "Origin": ORIGIN, "Authorization": "Bearer session"}
    async with TestClient(TestServer(create_app(mirror, "session", ORIGIN))) as client:
        payload = {"messages": [SUMMARY, SUMMARY], "confirm_mailbox": "box", "confirm_destination": "source"}
        # Distinct real messages with identical summaries would merge here.
        notion.fail_after_create = True
        assert (await client.post("/sync-summary", headers=headers, json=payload)).status == 503
        assert mirror.status()["last_successful_sync"] is None
        response = await client.post("/sync-summary", headers=headers, json=payload)
        assert response.status == 200
        assert notion.creates == 1
        assert "no stable message ID" in (await response.json())["last_successful_sync"]["coverage"][0]
        payload["confirm_destination"] = "other"
        assert (await client.post("/sync-summary", headers=headers, json=payload)).status == 400


def test_hidden_token_prompt_refuses_noninteractive_input(monkeypatch):
    import sys
    import tara.email_bridge as module
    import getpass
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(getpass, "getpass", lambda *a: pytest.fail("Must not prompt"))
    with pytest.raises(ValueError, match="interactive terminal"):
        module.prompt_token()


def test_hidden_token_prompt_refuses_echo_fallback(monkeypatch):
    import sys
    import warnings
    import getpass
    import tara.email_bridge as module
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    def no_hidden_input(*args):
        warnings.warn("cannot hide", getpass.GetPassWarning)
        pytest.fail("Must not reach echoed input")
    monkeypatch.setattr(getpass, "getpass", no_hidden_input)
    with pytest.raises(ValueError, match="refusing to echo"):
        module.prompt_token()


def test_check_only_validates_and_closes_without_server_or_local_writes(monkeypatch, capsys):
    import sys
    import tara.email_bridge as module
    calls = []
    class Client:
        def __init__(self, token, source, board):
            assert token == "synthetic-test-token"
        async def validate(self): calls.append("validate")
        async def close(self): calls.append("close")
    monkeypatch.setattr(module, "EmailNotion", Client)
    monkeypatch.setattr(module, "prompt_token", lambda: "synthetic-test-token")
    monkeypatch.setattr(module.os, "umask", lambda *args: pytest.fail("No local setup in check-only mode"))
    monkeypatch.setattr(module.web, "run_app", lambda *a, **kw: pytest.fail("No server in check-only mode"))
    monkeypatch.setattr(sys, "argv", ["bridge", "--extension-id", "a"*32, "--mailbox", "synthetic@example.invalid",
                                    "--data-source-id", "00000000-0000-0000-0000-000000000001", "--prompt-token", "--check-only"])
    module.main()
    assert calls == ["validate", "close"]
    assert "synthetic-test-token" not in capsys.readouterr().out


async def test_read_only_check_closes_on_failure():
    from tara.email_bridge import check_destination
    calls = []
    class Client:
        async def validate(self): raise RuntimeError("synthetic failure")
        async def close(self): calls.append("closed")
    with pytest.raises(RuntimeError):
        await check_destination(Client())
    assert calls == ["closed"]


async def test_first_seen_notion_date_separate_from_outlook_time():
    from tara.email_bridge import parse_summary
    notion = EmailNotion('unused', 'source')
    calls = []
    async def request(method, path, payload=None):
        calls.append(payload)
        return {'id':'synthetic-page'}
    notion.request = request
    msg = parse_summary(SUMMARY, 'box')
    msg.update(first_seen='2026-10-29T01:00:00.000+00:00', first_seen_source='Tara service receipt (arrival proxy)')
    await notion.create(msg)
    props = calls[-1]['properties']
    assert props['First seen']['date']['start'] == msg['first_seen']
    assert props['First seen source']['rich_text'][0]['text']['content'] == msg['first_seen_source']
    assert props['Sent']['date'] is None
    assert SUMMARY['visibleTime'] in calls[-1]['children'][0]['paragraph']['rich_text'][0]['text']['content']
