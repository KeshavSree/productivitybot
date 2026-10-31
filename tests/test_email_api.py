import json
import time
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from tara.email_api import EmailConfig, EmailQueue, MAILBOX, DESTINATION, ORIGIN, digest, install_email_api

SAMPLE = json.loads(Path('tests/fixtures/email/summary.json').read_text())

class Notion:
    def __init__(self):
        self.pages = {}
        self.offline = False
        self.lose_response = False
        self.creates = 0
    async def validate(self):
        if self.offline:
            raise RuntimeError('offline')
    async def find(self, key):
        return self.pages.get(key)
    async def create(self, message):
        self.creates += 1
        self.pages[message['id']] = 'synthetic-page'
        if self.lose_response:
            raise RuntimeError('lost response')
        return 'synthetic-page'
    async def close(self):
        pass


def config():
    return EmailConfig('synthetic-notion-token', digest('synthetic-pair-code'), time.time()+600)


def body():
    return {'confirm_mailbox':MAILBOX, 'confirm_destination':DESTINATION, 'messages':[SAMPLE]}


def test_pairing_retries_expiry_revocation_and_one_use(tmp_path):
    q = EmailQueue(tmp_path/'email.db', config(), Notion())
    device = q.pair('synthetic-pair-code', 'a'*64)
    assert q.pair('synthetic-pair-code', 'a'*64) == device
    with pytest.raises(ValueError):
        q.pair('synthetic-pair-code', 'b'*64)
    q.db.close()
    q = EmailQueue(tmp_path/'email.db', config(), Notion())
    assert q.authorized('a'*64)
    assert not q.authorized('b'*64)
    q.revoke(device)
    assert not q.authorized('a'*64)
    with pytest.raises(ValueError):
        q.pair('synthetic-pair-code', 'a'*64)
    q.config.pairing_expires = 0
    with pytest.raises(ValueError):
        q.pair('synthetic-pair-code', 'c'*64)


async def test_durable_accept_restart_offline_retry_and_lost_response(tmp_path):
    n = Notion(); n.offline = True
    q = EmailQueue(tmp_path/'email.db', config(), n)
    assert q.accept(body()) == {'accepted':[SAMPLE['source']], 'durable':True}
    q.accept(body())
    assert q.status()['pending_delivery'] == 1
    q.db.close()
    q = EmailQueue(tmp_path/'email.db', config(), n)
    await q.deliver()
    assert q.status()['delivery_errors'] == 1
    n.offline = False; n.lose_response = True
    await q.deliver()
    assert q.status()['pending_delivery'] == 1
    await q.deliver()
    assert q.status()['pending_delivery'] == 0
    assert n.creates == 1
    q.accept(body())
    assert q.status()['pending_delivery'] == 0


def test_scope_validation_is_atomic(tmp_path):
    q = EmailQueue(tmp_path/'email.db', config(), Notion())
    for bad in [{**body(), 'confirm_mailbox':'other@example.invalid'},
                {**body(), 'confirm_destination':'task-board'},
                {**body(), 'messages':[SAMPLE, {'kind':'eml'}]},
                {**body(), 'messages':[{**SAMPLE, 'source':'wrong'}]}]:
        with pytest.raises(ValueError):
            q.accept(bad)
    assert q.status()['pending_delivery'] == 0


async def test_http_origin_auth_scope_and_task_routes(tmp_path):
    app = web.Application(client_max_size=16*1024)
    async def health(request):
        return web.json_response({'status':'ok'})
    app.router.add_get('/health', health)
    n=Notion(); n.offline=True
    install_email_api(app, config(), tmp_path/'db', n)
    async with TestClient(TestServer(app)) as c:
        assert (await c.get('/health')).status == 200
        assert (await c.get('/email/status')).status == 401
        assert (await c.get('/email/status', headers={'Origin':'https://untrusted.invalid'})).status == 403
        assert (await c.get('/email/status', headers={'Origin':ORIGIN})).status == 401
        h={'Origin':ORIGIN}
        r=await c.post('/email/pair',headers=h,json={'code':'synthetic-pair-code','credential':'a'*64})
        assert r.status == 200
        h['Authorization']='Bearer '+'a'*64
        assert (await c.get('/email/status',headers={'Authorization':h['Authorization']})).status == 200
        assert (await c.get('/email/status',headers={'Origin':'null','Authorization':h['Authorization']})).status == 403
        assert (await c.post('/email/summaries',headers={'Authorization':h['Authorization']},json=body())).status == 403
        r=await c.post('/email/summaries',headers=h,json=body())
        assert r.status == 202
        assert (await r.json())['durable'] is True
        r=await c.get('/email/status',headers=h)
        assert (await r.json())['pending_delivery'] == 1
        assert (await c.post('/email/summaries',headers=h,json=[])).status == 400
        assert (await c.post('/email/summaries',headers=h,json={**body(),'confirm_destination':'tasks'})).status == 400


def test_unconfigured_has_no_email_routes(tmp_path):
    app=web.Application()
    install_email_api(app,None,tmp_path/'db')
    assert len(list(app.router.routes())) == 0
    assert not (tmp_path/'db').exists()


def test_failed_persistence_never_returns_acknowledgment(tmp_path):
    import sqlite3
    q=EmailQueue(tmp_path/'db',config(),Notion())
    q.db.execute('PRAGMA query_only=ON')
    with pytest.raises(sqlite3.OperationalError):
        q.accept(body())
    assert q.status()['pending_delivery'] == 0


async def test_hosted_batches_over_task_limit_and_task_endpoint_isolated(tmp_path):
    from tara.api import CaptureConfig, create_app
    from tara.core import TaskService
    from tara.store import Store
    from tara.email_bridge import parse_summary
    import hashlib
    store=Store(':memory:')
    app=create_app(TaskService(store,None),CaptureConfig('t'*32,42))
    n=Notion(); n.offline=True
    install_email_api(app,config(),tmp_path/'db',n)
    async with TestClient(TestServer(app)) as c:
        h={'Origin':ORIGIN}
        assert (await c.post('/email/pair',headers=h,json={'code':'synthetic-pair-code','credential':'c'*64})).status == 200
        h['Authorization']='Bearer '+'c'*64
        large={**SAMPLE, 'body':'synthetic preview '*550}
        canonical=json.dumps([large['sender'],large['subject'],large['timeDetail'] or large['visibleTime'],large['body']],ensure_ascii=False,separators=(',',':'))
        large['source']='summary:'+hashlib.sha256(canonical.encode()).hexdigest()
        assert len(json.dumps([large]*3)) > 16*1024
        assert (await c.post('/email/summaries',headers=h,json={**body(),'messages':[large]*3})).status == 202
        assert (await c.post('/capture',headers=h,json={'text':'synthetic task','request_id':'test'})).status == 401
        r=await c.post('/capture',headers={'Authorization':'Bearer '+'t'*32},json={'text':'synthetic task','request_id':'test'})
        assert r.status == 200
        r=await c.post('/capture',headers={'Authorization':'Bearer '+'t'*32},json={'text':'x'*20000,'request_id':'large'})
        assert r.status == 413
    store.close()


async def test_first_seen_survives_duplicates_restart_offline_and_lost_response(tmp_path, monkeypatch):
    import tara.email_api as module
    from datetime import datetime, timezone
    class Clock:
        value = datetime(2026, 10, 29, 1, 0, tzinfo=timezone.utc)
        @classmethod
        def now(cls, tz):
            assert tz == timezone.utc
            return cls.value
    monkeypatch.setattr(module, 'datetime', Clock)
    n = Notion()
    captured = []
    original_create = n.create
    async def create(msg):
        captured.append(dict(msg))
        return await original_create(msg)
    n.create = create
    q = EmailQueue(tmp_path/'db', config(), n)
    # Client-provided dates cannot influence service receipt time.
    q.accept({**body(), 'messages':[{**SAMPLE, 'first_seen':'1900-01-01'}]})
    first = q.db.execute('SELECT first_seen FROM email_receipts').fetchone()[0]
    assert first == '2026-10-29T01:00:00.000+00:00'
    Clock.value = datetime(2026, 10, 30, 2, 0, tzinfo=timezone.utc)
    q.accept(body())
    n.offline = True
    await q.deliver()
    q.db.close()
    q = EmailQueue(tmp_path/'db', config(), n)
    n.offline = False
    n.lose_response = True
    await q.deliver()
    await q.deliver()
    q.accept(body())
    assert q.db.execute('SELECT first_seen FROM email_receipts').fetchone()[0] == first
    assert captured[0]['first_seen'] == first
    assert captured[0]['first_seen_source'] == 'Tara service receipt (arrival proxy)'
    assert captured[0]['sent'] is None
    assert 'Displayed time: '+SAMPLE['visibleTime'] in captured[0]['body']
    assert n.creates == 1 and q.status()['pending_delivery'] == 0
    q.db.close()


def test_legacy_receipts_never_become_upgrade_or_recapture_time(tmp_path):
    from tara.email_bridge import parse_summary
    q = EmailQueue(tmp_path/'db', config(), Notion())
    msg = parse_summary(SAMPLE, MAILBOX)
    q.mirror.save(msg['id'], 'done', 'synthetic-page')
    # Simulate a pre-upgrade database, including an undelivered legacy payload.
    with q.db:
        q.db.execute('INSERT INTO email_outbox VALUES (?,?,NULL)', (msg['id'], json.dumps(msg)))
        q.db.execute('DROP TABLE email_receipts')
    q.db.close()
    q = EmailQueue(tmp_path/'db', config(), Notion())
    q.accept(body())
    assert q.db.execute('SELECT first_seen FROM email_receipts').fetchall() == [(None,)]
    assert q.db.execute('SELECT payload FROM email_outbox').fetchone()[0] == json.dumps(msg)
    q.db.close()


def test_receipt_and_queue_rollback_together(tmp_path):
    import sqlite3
    q = EmailQueue(tmp_path/'db', config(), Notion())
    q.db.execute("CREATE TRIGGER reject_outbox BEFORE INSERT ON email_outbox BEGIN SELECT RAISE(ABORT,'synthetic'); END")
    with pytest.raises(sqlite3.IntegrityError):
        q.accept(body())
    assert q.db.execute('SELECT count(*) FROM email_receipts').fetchone()[0] == 0
    assert q.status()['pending_delivery'] == 0
    q.db.close()


def test_utc_receipt_order_across_local_dst_transition(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    import tara.email_api as module
    zone = ZoneInfo('America/Indiana/Indianapolis')
    instants = [datetime(2026, 11, 1, 1, 30, tzinfo=zone, fold=fold).astimezone(timezone.utc) for fold in (0, 1)]
    class Clock:
        @staticmethod
        def now(tz):
            return instants.pop(0)
    monkeypatch.setattr(module, 'datetime', Clock)
    q = EmailQueue(tmp_path/'db', config(), Notion())
    q.accept(body())
    changed = {**SAMPLE, 'subject':'Second synthetic entry'}
    canonical = json.dumps([changed['sender'], changed['subject'], changed['timeDetail'] or changed['visibleTime'], changed['body']], ensure_ascii=False, separators=(',', ':'))
    changed['source'] = 'summary:' + digest(canonical)
    q.accept({**body(), 'messages':[changed]})
    dates = [r[0] for r in q.db.execute('SELECT first_seen FROM email_receipts ORDER BY first_seen')]
    assert dates == ['2026-11-01T05:30:00.000+00:00', '2026-11-01T06:30:00.000+00:00']
    q.db.close()
