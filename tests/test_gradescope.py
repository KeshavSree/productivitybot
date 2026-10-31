import asyncio
import json
from types import SimpleNamespace

import pytest

from tara.gradescope import GradescopeConfig, GradescopeImporter, gradescope_worker
from tara.store import Store


def config():
    return GradescopeConfig('synthetic-account', 42, {'123':'CS 373', '456':'STAT 417'}, '/private/session.json')


def snapshot():
    return {'version':1, 'courses':[
        {'id':'123', 'assignments':[{'id':'1', 'title':'Submit homework 1', 'due_date':'2026-11-01T23:59:00-05:00'}]},
        {'id':'456', 'assignments':[{'id':'1', 'title':'Problem set 1', 'due_date':'2026-11-01T23:59:00-05:00'}]}]}


def service(path):
    return SimpleNamespace(store=Store(path), sync_requested=asyncio.Event())


def test_atomic_identity_dedup_restart_course_scope_and_literal_title(tmp_path):
    s=service(tmp_path/'db'); importer=GradescopeImporter(s,config())
    assert importer.accept(snapshot())['added']==2
    assert s.sync_requested.is_set()
    assert len(s.store.open_tasks(42))==2
    assert {t.category for t in s.store.open_tasks(42)}=={'CS 373','STAT 417'}
    assert all(t.due_date == '2026-11-02T04:59:00+00:00' for t in s.store.open_tasks(42))
    s.store.close(); s=service(tmp_path/'db')
    assert GradescopeImporter(s,config()).accept(snapshot())['existing']==2
    assert not s.sync_requested.is_set()
    assert s.store.get(1).content=='Submit homework 1'
    s.store.close()


def test_preserve_user_changes_completion_and_deletion(tmp_path):
    s=service(tmp_path/'db'); importer=GradescopeImporter(s,config()); importer.accept(snapshot())
    s.store.set_content(1,'My edited title'); s.store.set_date(1,'2026-11-01')
    s.store.set_category(1,'Personal'); s.store.set_done(1)
    s.store.delete(2)
    changed=snapshot(); changed['courses'][0]['assignments'][0]['title']='Renamed remotely'
    assert importer.accept(changed)['added']==0
    task=s.store.get(1)
    assert (task.content,task.category,task.due_date,task.done)==('My edited title','Personal','2026-11-01',True)
    assert s.store.get(2) is None
    s.store.close()


def test_missing_id_skipped_missing_date_explicit_and_bad_snapshot_atomic(tmp_path):
    s=service(tmp_path/'db'); importer=GradescopeImporter(s,config())
    data=snapshot(); data['courses'][0]['assignments'].append({'id':'','title':'Unidentified'})
    result=importer.accept(data)
    assert result['missing_id']==1 and result['missing_due_date']==0
    for bad in ({'version':1,'courses':[]}, {'version':2,'courses':[]},
                {'version':1,'courses':[data['courses'][0]]*2}):
        with pytest.raises(ValueError): importer.accept(bad)
    data=snapshot(); data['courses'][1]['assignments'][0]['due_date']='tomorrow'
    with pytest.raises(ValueError): importer.accept(data)
    assert len(s.store.open_tasks(42))==2
    s.store.close()


def test_storage_failure_rolls_back_task_and_identity(tmp_path):
    import sqlite3
    s=service(tmp_path/'db'); importer=GradescopeImporter(s,config())
    s.store.db.execute("CREATE TRIGGER reject_import BEFORE INSERT ON gradescope_assignments BEGIN SELECT RAISE(ABORT,'synthetic'); END")
    with pytest.raises(sqlite3.IntegrityError): importer.accept(snapshot())
    assert not s.store.open_tasks(42)
    assert s.store.db.execute('SELECT count(*) FROM notion_sync').fetchone()[0]==0
    s.store.close()


async def test_worker_retries_without_buttons_and_failure_preserves_success(tmp_path,monkeypatch):
    import tara.gradescope as module
    s=service(tmp_path/'db'); calls=0; sleeps=0
    async def fetch(cfg):
        nonlocal calls
        calls+=1
        if calls in (1,3): raise RuntimeError('private upstream details')
        return snapshot()
    async def sleep(interval):
        nonlocal sleeps
        sleeps+=1
        if sleeps==3: raise asyncio.CancelledError()
    monkeypatch.setattr(module.asyncio,'sleep',sleep)
    with pytest.raises(asyncio.CancelledError): await gradescope_worker(s,config(),fetch)
    row=s.store.db.execute('SELECT * FROM gradescope_status').fetchone()
    assert row['last_success'] and row['error']
    assert 'private upstream' not in row['error']
    assert len(s.store.open_tasks(42))==2
    s.store.close()


def test_config_disabled_default_and_validated(tmp_path,monkeypatch):
    monkeypatch.delenv('GRADESCOPE_CONFIG',raising=False)
    assert GradescopeConfig.from_env() is None
    path=tmp_path/'config.json'; data=vars(config()); path.write_text(json.dumps(data))
    monkeypatch.setenv('GRADESCOPE_CONFIG',str(path))
    assert GradescopeConfig.from_env()==config()
    data['interval']=1; path.write_text(json.dumps(data))
    with pytest.raises(ValueError): GradescopeConfig.from_env()


def test_deadline_changes_update_only_unedited_open_tasks(tmp_path):
    s=service(tmp_path/'db'); importer=GradescopeImporter(s,config()); importer.accept(snapshot())
    data=snapshot(); data['courses'][0]['assignments'][0]['due_date']='2026-11-03T23:59:00-05:00'
    assert importer.accept(data)['updated_dates']==1
    assert s.store.get(1).due_date=='2026-11-04T04:59:00+00:00'
    s.store.set_date(1,'2026-12-01'); data['courses'][0]['assignments'][0]['due_date']='2026-11-05T23:59:00-05:00'
    assert importer.accept(data)['updated_dates']==0
    assert s.store.get(1).due_date=='2026-12-01'
    s.store.close()


def test_missing_deadline_waits_then_imports_and_naive_deadline_rejected(tmp_path):
    s=service(tmp_path/'db'); importer=GradescopeImporter(s,config())
    data=snapshot(); data['courses'][0]['assignments'][0]['due_date']=None
    result=importer.accept(data)
    assert result['added']==1 and result['missing_due_date']==1
    assert importer.accept(snapshot())['added']==1
    data['courses'][0]['assignments'][0]['due_date']='2026-11-01T01:30:00'
    with pytest.raises(ValueError,match='timezone'): importer.accept(data)
    s.store.close()


def test_adapter_uses_regular_due_date_not_late_cutoff_and_strips_grades():
    import importlib.util
    from datetime import datetime
    spec=importlib.util.spec_from_file_location('snapshot_adapter','scripts/gradescope_snapshot.py')
    adapter=importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)
    class Account:
        def get_assignments(self, course):
            return [SimpleNamespace(assignment_id='5',name='Synthetic',due_date=datetime.fromisoformat('2026-11-01T23:59:00-05:00'),late_due_date=datetime.fromisoformat('2026-11-02T23:59:00-05:00'),grade='private')]
    result=adapter.snapshot(Account(),['123'])
    assert result['courses'][0]['assignments']==[{'id':'5','title':'Synthetic','due_date':'2026-11-01T23:59:00-05:00'}]


def test_dst_offset_preserved_as_distinct_instants(tmp_path):
    s=service(tmp_path/'db'); importer=GradescopeImporter(s,config())
    data=snapshot()
    data['courses'][0]['assignments'][0]['due_date']='2026-11-01T01:30:00-04:00'
    data['courses'][1]['assignments'][0]['due_date']='2026-11-01T01:30:00-05:00'
    importer.accept(data)
    assert s.store.get(1).due_date=='2026-11-01T05:30:00+00:00'
    assert s.store.get(2).due_date=='2026-11-01T06:30:00+00:00'
    s.store.close()


def test_manual_deadline_override_stays_owned_by_user(tmp_path):
    s=service(tmp_path/'db'); importer=GradescopeImporter(s,config()); importer.accept(snapshot())
    s.store.set_date(1,'2026-12-01T00:00:00+00:00')
    data=snapshot(); data['courses'][0]['assignments'][0]['due_date']='2026-12-01T00:00:00+00:00'
    importer.accept(data)  # Upstream happens to catch up with user's chosen date.
    data['courses'][0]['assignments'][0]['due_date']='2026-12-02T00:00:00+00:00'
    importer.accept(data)
    assert s.store.get(1).due_date=='2026-12-01T00:00:00+00:00'
    s.store.close()


async def test_imported_deadline_reaches_existing_notion_date_outbox(tmp_path):
    from tara.core import TaskService
    class Notion:
        def __init__(self): self.dates=[]; self.creates=0
        async def ensure_schema(self): pass
        async def find_task(self, source): return None
        async def add_task(self, title, category, source):
            self.creates+=1
            return 'page-'+str(self.creates)
        async def update_task(self, page, category, done): pass
        async def set_date(self, page, date): self.dates.append((page,date))
    n=Notion(); s=TaskService(Store(tmp_path/'db'),n)
    importer=GradescopeImporter(s,config()); importer.accept(snapshot())
    for task in s.store.open_tasks(42): await s._push(task)
    assert n.dates==[('page-1','2026-11-02T04:59:00+00:00'),('page-2','2026-11-02T04:59:00+00:00')]
    importer.accept(snapshot())
    assert s.store.db.execute('SELECT count(*) FROM notion_sync').fetchone()[0]==0
    assert n.creates==2
    s.store.close()


def test_initial_cutoff_skips_old_work_but_keeps_existing_updates(tmp_path):
    from dataclasses import replace
    s=service(tmp_path/'db')
    importer=GradescopeImporter(s,replace(config(),not_before='2026-11-01T00:00:00+00:00'))
    data=snapshot()
    data['courses'][0]['assignments'][0]['due_date']='2026-10-01T00:00:00+00:00'
    assert importer.accept(data)['added']==1
    assert importer.accept(snapshot())['added']==1
    assert importer.accept(data)['updated_dates']==1
    assert len(s.store.open_tasks(42))==2
    s.store.close()
