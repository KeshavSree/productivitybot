"""Background, metadata-only ratings for new pages in Tara's task database."""

import asyncio
import fcntl
import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import numpy as np

from .task_gate import GATE_VERSION, is_task
from .notion import CATEGORY_PROP, TITLE_PROP, active_task, property_text
from .rating_model import History, Target, VERSION, exact_requests, homework, plan_votes, probabilities

log = logging.getLogger(__name__)
CAPABILITY = 'Capability'
RISK = 'Risk'
CAPABILITY_LABELS = ('1 - Autonomous', '2 - Human-Assisted Autonomous',
                     '3 - Agent-Assisted Manual', '4 - Physical')
RISK_LABELS = ('1 - Low Risk', '2 - Medium Risk', '3 - High Risk')


def rating_properties(tag):
    # Keep compatibility with decisions saved in the ledger before the output split.
    match = re.fullmatch(r'I([1-4]) · R([1-3])', tag)
    if not match:
        raise ValueError('Invalid saved task rating')
    capability, risk = map(int, match.groups())
    return {CAPABILITY: {'select': {'name': CAPABILITY_LABELS[capability - 1]}},
            RISK: {'select': {'name': RISK_LABELS[risk - 1]}}}


class Luna:
    def __init__(self, session, key):
        self.session, self.key = session, key

    async def vote(self, prompt):
        async with self.session.post('https://api.openai.com/v1/decisions', data=prompt,
                                     headers={'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'},
                                     allow_redirects=False) as response:
            response.raise_for_status()
            if response.status != 200:
                raise ValueError('Unexpected Decisions response status')
            body = bytearray()
            async for chunk in response.content.iter_chunked(8192):
                body.extend(chunk)
                if len(body) > 65536:
                    raise ValueError('Oversized Decisions response')
            return probabilities(json.loads(body))


async def ensure_tag_schema(notion):
    path = f'/databases/{notion.database_id}'
    props = (await notion._req('GET', path))['properties']
    for name, kind in {TITLE_PROP: 'title', CATEGORY_PROP: 'select', 'Done': 'checkbox'}.items():
        if props.get(name, {}).get('type') != kind:
            raise ValueError(f'Missing or incompatible task board field: {name}')
    missing = {}
    for name in (CAPABILITY, RISK):
        if name not in props:
            missing[name] = {'select': {}}
        elif props[name].get('type') != 'select':
            raise ValueError(f'{name} must be a select')
    if missing:
        await notion._req('PATCH', path, {'properties': missing})


def task_input(page, board):
    parent = page.get('parent', {}).get('database_id', '')
    if parent.replace('-', '').lower() != board.replace('-', '').lower() or not active_task(page):
        return None
    props = page['properties']
    if any(props.get(name, {}).get('select', False) is not None for name in (CAPABILITY, RISK)):
        return None
    title = property_text(props, TITLE_PROP, 'title')
    if not title.strip() or 'select' not in props.get(CATEGORY_PROP, {}):
        return None
    category = (props[CATEGORY_PROP]['select'] or {}).get('name') or '(none)'
    return Target(page['id'], title, category)


class Ledger:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS activation (board TEXT PRIMARY KEY, since TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS jobs (page TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                tag TEXT, finished INTEGER NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0,
                retry_at REAL NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS votes (fingerprint TEXT NOT NULL, prompt TEXT NOT NULL,
                scores TEXT NOT NULL, PRIMARY KEY(fingerprint, prompt));
        ''')

        # Existing ledgers retain pending votes, prepared tags, and manual-edit markers.
        columns = {row[1] for row in self.db.execute('PRAGMA table_info(jobs)')}
        if 'gate' not in columns:
            with self.db:
                self.db.execute('ALTER TABLE jobs ADD COLUMN gate TEXT')

    def save_gate(self, page, passed):
        decision = GATE_VERSION + (':task' if passed else ':note')
        with self.db:
            self.db.execute('UPDATE jobs SET gate=? WHERE page=?', (decision, page))

    def close(self):
        self.db.close()

    def since(self, board, now):
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO activation VALUES (?,?)',
                            (board, now.replace(second=0, microsecond=0).isoformat()))
        return self.db.execute('SELECT since FROM activation WHERE board=?', (board,)).fetchone()[0]

    def row(self, page):
        return self.db.execute('SELECT * FROM jobs WHERE page=?', (page,)).fetchone()

    def discard(self, page):
        with self.db:
            self.db.execute('DELETE FROM votes WHERE fingerprint IN (SELECT fingerprint FROM jobs WHERE page=? AND finished=0)', (page,))
            self.db.execute('DELETE FROM jobs WHERE page=? AND finished=0', (page,))

    def start(self, page, fingerprint):
        with self.db:
            self.db.execute('INSERT INTO jobs(page,fingerprint) VALUES (?,?)', (page, fingerprint))
        return self.row(page)

    def complete(self, page):
        # A durable terminal marker also preserves a later manual clearing of our tag.
        with self.db:
            self.db.execute('DELETE FROM votes WHERE fingerprint IN (SELECT fingerprint FROM jobs WHERE page=?)', (page,))
            self.db.execute("INSERT INTO jobs(page,fingerprint,finished) VALUES (?,'',1) "
                            'ON CONFLICT(page) DO UPDATE SET finished=1, tag=NULL', (page,))

    def cached_vote(self, key, prompt):
        row = self.db.execute('SELECT scores FROM votes WHERE fingerprint=? AND prompt=?', (key, prompt)).fetchone()
        return json.loads(row[0]) if row else None

    def save_vote(self, key, prompt, scores):
        with self.db:
            self.db.execute('INSERT INTO votes VALUES (?,?,?)', (key, prompt, json.dumps(scores)))

    def save_tag(self, page, tag):
        with self.db:
            self.db.execute('UPDATE jobs SET tag=? WHERE page=?', (tag, page))

    def defer(self, page, attempts, now):
        with self.db:
            self.db.execute('UPDATE jobs SET attempts=attempts+1, retry_at=? WHERE page=?',
                            (now + min(3600, 30 * 2 ** min(attempts, 7)), page))


class Edited(Exception):
    """The page changed after its input snapshot."""


class TaskRatings:
    def __init__(self, notion, history, luna, ledger):
        self.notion, self.history, self.luna, self.ledger = notion, history, luna, ledger
        self.board = notion.database_id

    async def check_current(self, target):
        fresh = await self.notion._req('GET', f'/pages/{target.page}')
        if task_input(fresh, self.board) != target:
            raise Edited()

    async def rate(self, target, key):
        if homework(target.title, target.category):
            return 3, 3
        plan = await asyncio.to_thread(plan_votes, self.history, target, int(key, 16))
        requests = exact_requests(plan.local, plan.hashes, np.array([len(p) for p in plan.prompts]))
        j = next(requests)
        while True:
            prompt = str(plan.hashes[j])
            scores = self.ledger.cached_vote(key, prompt)
            if scores is None:
                await self.check_current(target)
                scores = await self.luna.vote(plan.prompts[j])
                self.ledger.save_vote(key, prompt, scores)
            try:
                j = requests.send(scores)
            except StopIteration as decision:
                return decision.value

    async def process(self, page, now):
        page_id = page['id']
        row = self.ledger.row(page_id)
        if row and row['finished']:
            return 'finished', None
        if any(page['properties'].get(name, {}).get('select') for name in (CAPABILITY, RISK)):
            # Includes a successful PATCH whose acknowledgement was lost, and user-owned tags.
            self.ledger.complete(page_id)
            return 'already-rated', None
        target = task_input(page, self.board)
        if target is None:
            if row:
                self.ledger.discard(page_id)
            return 'ineligible', None
        key = hashlib.sha256(json.dumps([VERSION, self.history.digest, self.board, page_id,
                                         target.title, target.category]).encode()).hexdigest()
        if row is None or row['fingerprint'] != key:
            if row:
                self.ledger.discard(page_id)
            row = self.ledger.start(page_id, key)
        if row['retry_at'] > now:
            return 'deferred', row['retry_at']
        try:
            if row['gate'] == GATE_VERSION + ':note':
                return 'note', None
            if row['gate'] != GATE_VERSION + ':task':
                passed = await is_task(target.title)
                await self.check_current(target)
                self.ledger.save_gate(page_id, passed)
                if not passed:
                    return 'note', None
            tag = row['tag']
            if tag is None:
                interaction, risk = await self.rate(target, key)
                tag = f'I{interaction} · R{risk}'
                self.ledger.save_tag(page_id, tag)
            await self.check_current(target)
            await self.notion._req('PATCH', f'/pages/{page_id}', {'properties': rating_properties(tag)})
            self.ledger.complete(page_id)
            return 'rated', None
        except Edited:
            self.ledger.discard(page_id)
            return 'edited', now + 8
        except Exception as error:
            self.ledger.defer(page_id, row['attempts'], now)
            log.warning('Task rating deferred (%s, status=%s)', type(error).__name__, getattr(error, 'status', None))
            return 'deferred', self.ledger.row(page_id)['retry_at']

    async def scan(self, since, exclude_page=None):
        cursor, seen = None, set()
        while True:
            query = {'page_size': 100, 'filter': {'and': [
                {'timestamp': 'created_time', 'created_time': {'on_or_after': since}},
                {'property': 'Done', 'checkbox': {'equals': False}},
            ]}}
            if cursor:
                query['start_cursor'] = cursor
            batch = await self.notion._req('POST', f'/databases/{self.board}/query', query)
            for page in batch['results']:
                if page['id'] == exclude_page:
                    continue
                try:
                    await self.process(page, time.time())
                except (KeyError, TypeError, ValueError):
                    log.warning('Skipped a malformed task board record during rating discovery')
            if not batch.get('has_more'):
                return
            cursor = batch.get('next_cursor')
            if not cursor or cursor in seen:
                raise ValueError('Invalid task board pagination')
            seen.add(cursor)


async def task_rating_worker(service, history_file, directory, hooks=None):
    """Run independently of capture, using the task board and the worker's private state directory."""
    while True:
        try:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / 'task-ratings.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if service.notion is None:
                    raise ValueError('Task board unavailable')
                with closing(Ledger(directory / 'task-ratings.sqlite3')) as ledger:
                    since = ledger.since(service.notion.database_id, datetime.now(timezone.utc))
                    history = await asyncio.to_thread(History.load, history_file)
                    key = os.environ['OPENAI_API_KEY']
                    if not key.strip():
                        raise ValueError('Empty Decisions credential')
                    await ensure_tag_schema(service.notion)
                    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
                        ratings = TaskRatings(service.notion, history, Luna(session, key), ledger)
                        if hooks is not None:
                            await hooks.run(ratings, since)
                            return
                        await ratings.scan(since)
                        log.info('Task rating worker completed its initial Notion scan')
                        while True:
                            await asyncio.sleep(30)
                            await ratings.scan(since)
        except Exception as error:
            log.warning('Task rating worker deferred (%s, status=%s)', type(error).__name__, getattr(error, 'status', None))
        await asyncio.sleep(60)
