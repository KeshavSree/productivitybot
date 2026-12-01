import asyncio
import copy
import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from tara import task_ratings as worker
from tara.rating_model import History, VotePlan
from tara.task_ratings import Ledger, Luna, CAPABILITY, RISK, TaskRatings, ensure_tag_schema

NOW = datetime(2026, 11, 30, 12, 0, 15, tzinfo=timezone.utc)


def page(key='p1', title='Read a synthetic lab report', category='Lab', when=NOW):
    return {'id': key, 'parent':{'type':'database_id','database_id':'board'}, 'created_time':when.isoformat(),
            'properties':{'Task':{'title':[{'plain_text':title}]}, 'Category':{'select':{'name':category}},
                          'Done':{'checkbox':False}, 'Date':{'date':{'start':'2027-02-01'}},
                          CAPABILITY:{'select':None}, RISK:{'select':None}}}


class Board:
    database_id = 'board'

    def __init__(self, pages):
        self.pages = {p['id']:p for p in pages}
        self.schema = {k:{'type':kind} for k,kind in [('Task','title'),('Category','select'),('Done','checkbox'),
                                                      (CAPABILITY,'select'),(RISK,'select')]}
        self.writes, self.queries = [], []
        self.failure = None

    async def _req(self, method, path, body=None):
        if path == '/databases/board':
            if method == 'PATCH':
                self.writes.append((path,body))
            return {'properties':self.schema}
        if path == '/databases/board/query':
            assert method == 'POST'
            self.queries.append(body)
            created, done = body['filter']['and']
            assert created['timestamp'] == 'created_time' and done == {'property':'Done','checkbox':{'equals':False}}
            cutoff = datetime.fromisoformat(created['created_time']['on_or_after'])
            rows = [p for p in self.pages.values() if datetime.fromisoformat(p['created_time']) >= cutoff
                    and not p['properties']['Done']['checkbox']]
            offset = int(body.get('start_cursor', 0))
            more = offset+2 < len(rows)
            return {'results': copy.deepcopy(rows[offset:offset+2]), 'has_more':more,
                    'next_cursor':str(offset+2) if more else None}
        assert path.startswith('/pages/')
        data = self.pages[path.split('/')[-1]]
        if method == 'GET':
            return copy.deepcopy(data)
        assert method == 'PATCH' and set(body) == {'properties'} and set(body['properties']) == {CAPABILITY, RISK}
        self.writes.append((path, copy.deepcopy(body)))
        if self.failure == 'before':
            raise TimeoutError('Synthetic failure before write')
        data['properties'].update(body['properties'])
        if self.failure == 'after':
            raise TimeoutError('Synthetic lost acknowledgement')
        return data


class Provider:
    def __init__(self):
        self.asked, self.successful = [], []
        self.after = None
        self.fail_at = None

    async def vote(self, prompt):
        self.asked.append(prompt)
        if len(self.asked) == self.fail_at:
            raise TimeoutError('Synthetic provider failure')
        self.successful.append(prompt)
        if self.after:
            self.after()
        return [0, 1, 0, 0, 0, 1, 0]


@pytest.fixture
def history():
    rows = tuple(dict(title=f'Synthetic source {i}', category='Demo', interaction=str(1+i%4), risk=str(1+i%3))
                 for i in range(24))
    return History(tuple(f'h{i}' for i in range(24)), rows, 'fixture-history')


@pytest.fixture
def cheap_plan(monkeypatch):
    prompts = [f'synthetic-{i}'.encode() for i in range(70)]
    plan = VotePlan(np.tile([.25]*4 + [1/3]*3, (70,1)), prompts,
                    np.array([hashlib.sha256(p).hexdigest() for p in prompts]))
    monkeypatch.setattr(worker, 'plan_votes', lambda *_: plan)


async def test_new_task_paths_only_publish_an_informational_tag(tmp_path, history):
    pages = [page(), page('gradescope','Complete HW4','CS 373'), page('notion','Review another experiment'),
             page('old',when=NOW-timedelta(days=1)), page('finished')]
    pages[-1]['properties']['Done']['checkbox'] = True
    notion, provider = Board(pages), Provider()
    ledger = Ledger(tmp_path/'db')
    since = ledger.since('board', NOW)
    baseline = copy.deepcopy(notion.pages)
    processor = TaskRatings(notion, history, provider, ledger)
    await processor.scan(since)
    assert len(notion.queries) == 2
    assert [k for k,_ in notion.writes] == ['/pages/p1','/pages/gradescope','/pages/notion']
    assert [tuple(w['properties'][n]['select']['name'] for n in (CAPABILITY, RISK)) for _, w in notion.writes] == [
        ('2 - Human-Assisted Autonomous', '2 - Medium Risk'), ('3 - Agent-Assisted Manual', '3 - High Risk'),
        ('2 - Human-Assisted Autonomous', '2 - Medium Risk')]
    for k,p in notion.pages.items():
        assert {a:b for a,b in p['properties'].items() if a not in (CAPABILITY, RISK)} == {
            a:b for a,b in baseline[k]['properties'].items() if a not in (CAPABILITY, RISK)}
    assert all('Complete HW4' not in json.loads(p)['input'] for p in provider.asked)
    assert all(set(json.loads(json.loads(p)['input'].split('\n',1)[1])['target']) == {'title','category'} for p in provider.asked)
    fee = len(provider.asked)
    ledger.close()
    ledger = Ledger(tmp_path/'db')
    assert ledger.since('board',NOW+timedelta(days=1)) == since
    # User clears one published tag and edits another after delivery.
    notion.pages['p1']['properties'][CAPABILITY]['select'] = None
    notion.pages['notion']['properties'][CAPABILITY]['select'] = {'name':'My own tag'}
    await TaskRatings(notion,history,provider,ledger).scan(since)
    assert len(notion.writes)==3 and len(provider.asked)==fee
    assert 'synthetic lab report' not in '\n'.join(ledger.db.iterdump())
    ledger.close()


@pytest.mark.parametrize('change', ['done','archived','moved','title','category','manual-tag'])
async def test_midflight_edits_stop_further_calls_and_publication(tmp_path, history, cheap_plan, change):
    p = page()
    notion, provider, ledger = Board([p]), Provider(), Ledger(tmp_path/'db')
    def edit():
        props = p['properties']
        if change == 'done': props['Done']['checkbox'] = True
        if change == 'archived': p['in_trash'] = True
        if change == 'moved': p['parent']['database_id'] = 'other-board'
        if change == 'title': props['Task']['title'][0]['plain_text'] += ' edited'
        if change == 'category': props['Category']['select'] = {'name':'Today'}
        if change == 'manual-tag': props[CAPABILITY]['select'] = {'name':'Human choice'}
    provider.after = edit
    await TaskRatings(notion,history,provider,ledger).process(copy.deepcopy(p),0)
    assert len(provider.asked)==1 and not notion.writes
    assert ledger.db.execute('SELECT COUNT(*) FROM votes').fetchone()[0]==0
    ledger.close()


async def test_existing_ratings_and_blank_titles_are_skipped(tmp_path, history):
    pages = [page(str(i)) for i in range(3)]
    pages[0]['properties'][CAPABILITY]['select'] = {'name':'Existing user label'}
    pages[1]['properties'][RISK]['select'] = {'name':'Existing risk'}
    pages[2]['properties']['Task']['title'] = []
    notion, provider, ledger = Board(pages), Provider(), Ledger(tmp_path/'db')
    await TaskRatings(notion,history,provider,ledger).scan(NOW.replace(second=0).isoformat())
    assert not provider.asked and not notion.writes
    ledger.close()


@pytest.mark.parametrize('failure', ['before','after'])
async def test_paid_votes_and_final_tag_survive_failures_and_restart(tmp_path, history, cheap_plan, failure):
    p, provider, db = page(), Provider(), tmp_path/'db'
    notion, ledger = Board([p]), Ledger(db)
    provider.fail_at = 4
    processor = TaskRatings(notion,history,provider,ledger)
    await processor.process(p,0)
    assert len(provider.successful)==3 and not notion.writes
    await processor.process(p,1)
    assert len(provider.asked)==4
    ledger.close()
    ledger = Ledger(db)
    processor = TaskRatings(notion,history,provider,ledger)
    notion.failure = failure
    await processor.process(p,31)
    assert len(provider.successful) == len(set(provider.successful)) < 70
    assert ledger.row('p1')['tag'] == 'I2 · R2'
    paid = len(provider.asked)
    ledger.close()
    ledger = Ledger(db)
    notion.failure = None
    processor = TaskRatings(notion,history,provider,ledger)
    await processor.process(p,200)
    await processor.process(p,201)
    assert len(provider.asked)==paid and ledger.row('p1')['finished']
    assert len(notion.writes)==(2 if failure=='before' else 1)
    assert p['properties'][CAPABILITY]['select']['name'] == '2 - Human-Assisted Autonomous'
    assert p['properties'][RISK]['select']['name'] == '2 - Medium Risk'
    ledger.close()


async def test_schema_adds_only_output_and_checks_required_board_fields():
    notion = Board([])
    await ensure_tag_schema(notion)
    assert not notion.writes
    del notion.schema[CAPABILITY]
    await ensure_tag_schema(notion)
    assert notion.writes == [('/databases/board', {'properties': {CAPABILITY:{'select':{}}}})]
    del notion.schema['Done']
    with pytest.raises(ValueError, match='Done'):
        await ensure_tag_schema(notion)
    assert len(notion.writes)==1


async def test_worker_reports_ready_after_first_successful_board_scan(tmp_path, history, monkeypatch, caplog):
    scanned = asyncio.Event()

    class EmptyBoard(Board):
        async def _req(self, method, path, body=None):
            result = await super()._req(method, path, body)
            if path == '/databases/board/query':
                scanned.set()
            return result

    board = EmptyBoard([])
    monkeypatch.setattr(History, 'load', lambda path: history)
    monkeypatch.setenv('OPENAI_API_KEY', 'synthetic-key')
    with caplog.at_level(logging.INFO, logger=worker.__name__):
        task = asyncio.create_task(worker.task_rating_worker(SimpleNamespace(notion=board), 'fixture.csv', tmp_path))
        try:
            await asyncio.wait_for(scanned.wait(), timeout=5)
            assert 'Task rating worker completed its initial Notion scan' in caplog.messages
            assert not board.writes
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_luna_transport_fixed_host_no_redirects_bounded_response():
    calls = []
    class Response:
        status = 200
        def raise_for_status(self): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        @property
        def content(self): return self
        async def iter_chunked(self,size): yield b'x'*65537
    class Session:
        def post(self,url,**kw):
            calls.append((url,kw)); return Response()
    with pytest.raises(ValueError, match='Oversized'):
        await Luna(Session(),'synthetic-key').vote(b'synthetic')
    assert calls[0][0]=='https://api.openai.com/v1/decisions' and not calls[0][1]['allow_redirects']


@pytest.mark.parametrize(('title','decision'), [
    ('Book flight', True), ('CS 211 HW4', True), ('https://example.org/reference', False),
    ('What if we used green?', False), ('Compare annual vs monthly transit passes', None),
    ('What if the meeting moves?', None), ('Parallels between marching band and work process', None),
])
def test_task_gate_routes_overlap_and_no_match_to_deberta(title, decision):
    from tara.task_gate import rule_decision
    assert rule_decision(title) is decision


async def test_non_task_precedes_ensemble_and_is_reconsidered_on_edit(tmp_path, history, cheap_plan, monkeypatch):
    p = page(title='Parallels between the two examples')
    board, provider = Board([p]), Provider()
    calls = []

    async def gate(title):
        calls.append(title)
        return title.startswith('Review')

    monkeypatch.setattr(worker, 'is_task', gate)
    with worker.closing(Ledger(tmp_path/'db')) as db:
        await TaskRatings(board, history, provider, db).process(p, 0)
    with worker.closing(Ledger(tmp_path/'db')) as db:
        processor = TaskRatings(board, history, provider, db)
        await processor.process(p, 1)
        assert len(calls) == 1 and not provider.asked and not board.writes
        p['properties']['Task']['title'][0]['plain_text'] = 'Review the two examples'
        await processor.process(p, 2)
        assert len(calls) == 2 and provider.asked and len(board.writes) == 1


async def test_gate_failure_defers_saved_predeployment_tag(tmp_path, history, monkeypatch):
    p = page()
    board, provider = Board([p]), Provider()
    with worker.closing(Ledger(tmp_path/'db')) as db:
        target = worker.task_input(p, 'board')
        key = hashlib.sha256(json.dumps([worker.VERSION, history.digest, 'board', 'p1',
                                          target.title, target.category]).encode()).hexdigest()
        db.start('p1', key)
        db.save_tag('p1', 'I1 · R1')
        async def failed(title):
            raise RuntimeError('Synthetic model failure')
        monkeypatch.setattr(worker, 'is_task', failed)
        processor = TaskRatings(board, history, provider, db)
        await processor.process(p, 0)
        assert db.row('p1')['retry_at'] > 0 and not provider.asked and not board.writes
        async def note(title):
            return False
        monkeypatch.setattr(worker, 'is_task', note)
        await processor.process(p, 60)
        assert db.row('p1')['gate'].endswith(':note') and not board.writes


async def test_packaged_spam_gate_skips_ratings(tmp_path, history):
    p = page(title='asdlkfas')
    board, provider = Board([p]), Provider()
    with worker.closing(Ledger(tmp_path/'db')) as db:
        processor = TaskRatings(board, history, provider, db)
        assert await processor.process(p, 0) == ('note', None)
        assert db.row('p1')['gate'] == worker.GATE_VERSION + ':note'
    assert not provider.asked and not board.writes


@pytest.mark.parametrize('title', ['Mtg w Priya', 'Nginx config cleanup', '会議の準備'])
def test_noise_filter_defers_meaningful_titles(title):
    from tara.task_noise import is_noise, packaged_model
    assert not is_noise(title, packaged_model())


async def test_positive_rule_still_bypasses_noise_filter():
    from tara.task_gate import is_task
    assert await is_task('test asdfasdf')
