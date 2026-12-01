"""Notion's signed task-rating trigger. Only identifiers and scheduling state enter the queue."""
import asyncio
import hashlib
import hmac
import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from uuid import UUID

from aiohttp import web

from .notion import NotionError

ROUTE = '/webhooks/notion/task-ratings'
DEBOUNCE = 8
EVENTS = {'page.created', 'page.properties_updated'}
log = logging.getLogger(__name__)


def canonical(value):
    return str(UUID(value)) if isinstance(value, str) else None


class RatingHooks:
    def __init__(self, directory, board, source, integration, workspace, mode):
        if mode not in ('parallel', 'webhook'):
            raise ValueError('Invalid task webhook mode')
        self.mode = mode
        self.board, self.source, self.integration, self.workspace = map(canonical, (board, source, integration, workspace))
        self.directory = Path(directory) / 'rating-webhooks'
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / 'events.sqlite3')
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS enrollment (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), armed_until REAL NOT NULL DEFAULT 0,
                token TEXT, trusted INTEGER NOT NULL DEFAULT 0, subscription TEXT, trial_page TEXT);
            INSERT OR IGNORE INTO enrollment(singleton) VALUES(1);
            CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY, page TEXT, kind TEXT, received REAL);
            CREATE TABLE IF NOT EXISTS pending (page TEXT PRIMARY KEY, generation INTEGER, due REAL, attempts INTEGER);
            CREATE TABLE IF NOT EXISTS outcomes (page TEXT PRIMARY KEY, runs INTEGER, ratings INTEGER, last_result TEXT);
            CREATE INDEX IF NOT EXISTS pending_due ON pending(due);
        ''')
        self.wake = asyncio.Event()

    def close(self):
        self.db.close()

    def enroll(self, value, now):
        if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{16,256}', value):
            return 400
        with self.db:
            state = self.db.execute('SELECT * FROM enrollment').fetchone()
            if state['trusted'] or now >= state['armed_until']:
                return 403
            if state['token'] is not None and not hmac.compare_digest(state['token'], value):
                return 409
            self.db.execute('UPDATE enrollment SET token=?', (value,))
        return 204

    def receive(self, raw, signature, now):
        state = self.db.execute('SELECT * FROM enrollment').fetchone()
        if not signature or not state['trusted']:
            try:
                body = json.loads(raw)
            except (ValueError, UnicodeError, RecursionError):
                return 400
            if isinstance(body, dict) and set(body) == {'verification_token'}:
                candidate = body['verification_token']
                if signature:
                    if not isinstance(candidate, str) or not candidate.isascii() or len(candidate) > 256:
                        return 400
                    expected = 'sha256=' + hmac.new(candidate.encode(), raw, hashlib.sha256).hexdigest()
                    if not signature.isascii() or not hmac.compare_digest(signature, expected):
                        return 401
                return self.enroll(candidate, now)
            if not signature:
                return 401
        if not state['trusted']:
            return 503
        expected = 'sha256=' + hmac.new(state['token'].encode(), raw, hashlib.sha256).hexdigest()
        if not signature.isascii() or not hmac.compare_digest(signature, expected):
            return 401
        try:
            body = json.loads(raw)
            integration = canonical(body['integration_id'])
            workspace = canonical(body['workspace_id'])
            if integration != self.integration or workspace != self.workspace:
                log.warning('Signed task webhook scope mismatch (workspace=%s integration=%s)', workspace, integration)
                return 403
            subscription = canonical(body['subscription_id'])
            if not subscription or (state['subscription'] and subscription != state['subscription']):
                return 403
            kind = body['type']
            if kind not in EVENTS or body['entity']['type'] != 'page':
                return 204
            parent = body['data']['parent']
            allowed_parent = {'database': self.board, 'data_source': self.source}.get(parent['type'])
            if not allowed_parent or canonical(parent['id']) != allowed_parent:
                return 204
            event, page = canonical(body['id']), canonical(body['entity']['id'])
            if not event or not page:
                return 400
        except (KeyError, TypeError, ValueError, UnicodeError, RecursionError):
            return 400
        with self.db:
            self.db.execute('UPDATE enrollment SET subscription=COALESCE(subscription,?)', (subscription,))
            new = self.db.execute('INSERT OR IGNORE INTO receipts VALUES(?,?,?,?)', (event, page, kind, now))
            if new.rowcount:
                self.db.execute('''INSERT INTO pending VALUES(?,1,?,0) ON CONFLICT(page) DO UPDATE
                    SET generation=generation+1, due=excluded.due, attempts=0''', (page, now + DEBOUNCE))
        self.wake.set()
        return 204

    async def handle(self, request):
        if request.content_type != 'application/json':
            return web.Response(status=415)
        raw = await request.clone(client_max_size=1024 * 1024).read()
        try:
            status = self.receive(raw, request.headers.get('X-Notion-Signature'), time.time())
            if status >= 400:
                log.info('Task webhook request declined (status=%d)', status)
        except sqlite3.Error:
            log.error('Task webhook persistence unavailable')
            status = 503
        return web.Response(status=status, headers={'Cache-Control': 'no-store'})

    def recover_jobs(self, ledger):
        # Only local unfinished jobs. Covers retries accepted by the old polling worker.
        rows = ledger.db.execute("""SELECT page,retry_at FROM jobs WHERE finished=0
                                AND (gate IS NULL OR gate NOT LIKE '%:note')""")
        with self.db:
            self.db.executemany('INSERT OR IGNORE INTO pending VALUES(?,1,?,0)', rows)

    async def deliver(self, job, ratings):
        page_id = job['page']
        retry_at = None
        outcome = 'finished'
        try:
            old = ratings.ledger.row(page_id)
            if not old or not old['finished']:
                page = await ratings.notion._req('GET', f'/pages/{page_id}')
                if canonical(page['id']) != page_id:
                    raise ValueError('Mismatched webhook page')
                outcome = 'outside-board'
                if canonical(page.get('parent', {}).get('database_id')) == self.board:
                    outcome, retry_at = await ratings.process(page, time.time())
        except Exception as error:
            outcome = 'missing'
            if not isinstance(error, NotionError) or error.status != 404:
                outcome = 'deferred'
                retry_at = time.time() + min(3600, 15 * 2 ** min(job['attempts'], 8))
                log.warning('Task webhook deferred (%s)', type(error).__name__)
        # A new event during an await increments generation. Preserve its new due time.
        where = (page_id, job['generation'])
        with self.db:
            self.db.execute('''INSERT INTO outcomes VALUES(?,1,?,?) ON CONFLICT(page) DO UPDATE SET
                runs=runs+1,ratings=ratings+excluded.ratings,last_result=excluded.last_result''',
                (page_id, int(outcome == 'rated'), outcome))
            if retry_at is None:
                self.db.execute('DELETE FROM pending WHERE page=? AND generation=?', where)
            else:
                self.db.execute('UPDATE pending SET attempts=attempts+1,due=? WHERE page=? AND generation=?',
                                (retry_at, *where))

    async def run(self, ratings, since):
        self.recover_jobs(ratings.ledger)
        next_scan = 0
        log.info('Task rating webhook consumer ready (mode=%s)', self.mode)
        while True:
            self.wake.clear()
            now = time.time()
            if self.mode == 'parallel' and now >= next_scan:
                trial = self.db.execute('SELECT trial_page FROM enrollment').fetchone()[0]
                try:
                    await ratings.scan(since, exclude_page=trial)
                except Exception as error:
                    log.warning('Parallel task-rating scan deferred (%s)', type(error).__name__)
                else:
                    if next_scan == 0:
                        log.info('Task rating worker completed its initial Notion scan')
                next_scan = time.time() + 30
            row = self.db.execute('SELECT * FROM pending ORDER BY due LIMIT 1').fetchone()
            if row and row['due'] <= time.time():
                await self.deliver(row, ratings)
                continue
            deadlines = [row['due']] if row else []
            if self.mode == 'parallel':
                deadlines.append(next_scan)
            timeout = max(0, min(deadlines)-time.time()) if deadlines else None
            try:
                await asyncio.wait_for(self.wake.wait(), timeout)
            except asyncio.TimeoutError:
                pass
