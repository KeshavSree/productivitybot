import asyncio
import hashlib
import hmac
import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from tara.rating_webhooks import RatingHooks, DEBOUNCE, ROUTE
from tara.task_ratings import Ledger

BOARD,SOURCE,BOT,SPACE,SUB,PAGE = [str(uuid.UUID(int=n)) for n in range(1,7)]
KEY = 'synthetic_test_token_never_used_in_production'


def hooks(directory, mode='webhook'):
    return RatingHooks(directory, BOARD,SOURCE,BOT,SPACE,mode)


def event(kind='page.created'):
    return dict(type=kind,id=str(uuid.uuid4()),subscription_id=SUB,integration_id=BOT,workspace_id=SPACE,
                entity={'type':'page','id':PAGE},data={'parent':{'type':'database','id':BOARD}})


def encoded(e):
    raw=json.dumps(e,indent=2).encode()
    return raw,'sha256='+hmac.new(KEY.encode(),raw,hashlib.sha256).hexdigest()


def trust(h):
    with h.db:
        h.db.execute('UPDATE enrollment SET armed_until=999')
    assert h.enroll(KEY,0)==204
    with h.db:
        h.db.execute('UPDATE enrollment SET trusted=1')


async def test_http_enrollment_authentication_scope_and_replay(tmp_path):
    h=hooks(tmp_path);app=web.Application();app.router.add_post(ROUTE,h.handle)
    async with TestClient(TestServer(app)) as client:
        body={'verification_token':KEY}
        assert (await client.post(ROUTE,json=body)).status==403
        assert (await client.post(ROUTE,json=event())).status==401
        with h.db:h.db.execute('UPDATE enrollment SET armed_until=9999999999')
        raw_token, token_signature = encoded(body)
        def signed_headers(signature):
            return {'Content-Type': 'application/json', 'X-Notion-Signature': signature}
        assert (await client.post(ROUTE, data=raw_token+b' ', headers=signed_headers(token_signature))).status==401
        assert (await client.post(ROUTE, data=raw_token, headers=signed_headers(token_signature))).status==204
        assert h.db.execute('SELECT trusted FROM enrollment').fetchone()[0]==0
        assert (await client.post(ROUTE,json=body)).status==204
        assert h.enroll(KEY+'different',1)==409
        e=event();raw,sig=encoded(e)
        async def send(r,s):
            return await client.post(ROUTE,data=r,headers={'Content-Type':'application/json','X-Notion-Signature':s})
        assert (await send(raw,sig)).status==503
        with h.db:h.db.execute('UPDATE enrollment SET trusted=1')
        assert (await send(raw+b' ',sig)).status==401
        assert (await send(raw,sig)).status==204
        before=tuple(h.db.execute('SELECT * FROM pending').fetchone())
        assert (await send(raw,sig)).status==204
        assert tuple(h.db.execute('SELECT * FROM pending').fetchone())==before
        assert h.enroll(KEY,1)==403
        for field in ('workspace_id','integration_id','subscription_id'):
            assert h.receive(*encoded(dict(e,**{field:str(uuid.uuid4())})),12)==403
        f=event();f['data']['parent']['id']=str(uuid.uuid4())
        assert h.receive(*encoded(f),12)==204
        assert h.db.execute('SELECT count(*) FROM receipts').fetchone()[0]==1
        f=event('page.properties_updated');f['data']['parent']={'type':'data_source','id':SOURCE}
        assert h.receive(*encoded(f),15)==204
        assert tuple(h.db.execute('SELECT generation,due FROM pending').fetchone())==(2,15+DEBOUNCE)
    h.close()


async def test_restart_new_events_during_delivery_and_retry(tmp_path):
    h=hooks(tmp_path);trust(h);h.receive(*encoded(event()),0);h.close();h=hooks(tmp_path)
    ledger=Ledger(tmp_path/'ledger')
    board=SimpleNamespace(_req=AsyncMock(return_value={'id':PAGE,'parent':{'database_id':BOARD}}))
    async def racing(page,now):
        h.receive(*encoded(event('page.properties_updated')),21)
        return 'deferred',500
    ratings=SimpleNamespace(ledger=ledger,notion=board,process=racing)
    job=lambda:h.db.execute('SELECT * FROM pending').fetchone()
    await h.deliver(job(),ratings);assert (job()['generation'],job()['due'])==(2,21+DEBOUNCE)
    board._req.side_effect=TimeoutError()
    await h.deliver(job(),ratings);assert job()['attempts']==1
    board._req.side_effect=None
    ratings.process=AsyncMock(return_value=('deferred',900))
    await h.deliver(job(),ratings);assert job()['due']==900
    ratings.process=AsyncMock(return_value=('ineligible',None))
    await h.deliver(job(),ratings);assert not job()
    h.receive(*encoded(event('page.properties_updated')),30)
    ledger.complete(PAGE)
    board._req.reset_mock();await h.deliver(job(),ratings)
    assert not job() and not board._req.called
    ledger.close();h.close()


async def test_webhook_only_sleeps_until_event_and_never_scans(tmp_path):
    h=hooks(tmp_path);trust(h);ledger=Ledger(tmp_path/'ledger')
    observed=asyncio.Event()
    async def process(page,now):
        observed.set()
        return 'rated',None
    ratings=SimpleNamespace(ledger=ledger,scan=AsyncMock(),process=process,
                            notion=SimpleNamespace(_req=AsyncMock(return_value={'id':PAGE,'parent':{'database_id':BOARD}})))
    runner=asyncio.create_task(h.run(ratings,'unused'))
    await asyncio.sleep(0)
    h.receive(*encoded(event()),0)
    await asyncio.wait_for(observed.wait(),2)
    runner.cancel();await asyncio.gather(runner,return_exceptions=True)
    assert not ratings.scan.called and not h.db.execute('SELECT 1 FROM pending').fetchone()
    assert h.db.execute('SELECT ratings FROM outcomes').fetchone()[0]==1
    ledger.close();h.close()
