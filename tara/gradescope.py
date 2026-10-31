"""Opt-in Gradescope assignments and deadline updates -> existing Tara task outbox."""
import asyncio
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)
MAX_OUTPUT = 2 * 1024 * 1024


@dataclass(frozen=True)
class GradescopeConfig:
    account: str
    user_id: int
    courses: dict[str, str]
    session_file: str
    interval: int = 900
    python: str = sys.executable
    not_before: str | None = None

    @classmethod
    def from_env(cls):
        path = os.getenv('GRADESCOPE_CONFIG')
        if not path:
            return None
        data = json.loads(Path(path).read_text())
        config = cls(**data)
        if (not isinstance(config.account, str) or not config.account.strip()
                or type(config.user_id) is not int or config.user_id <= 0
                or type(config.interval) is not int or config.interval < 300
                or not isinstance(config.courses, dict) or not config.courses
                or any(not re.fullmatch(r'[0-9]+', k) or not isinstance(v, str)
                       or not v.strip() or len(v) > 100 for k, v in config.courses.items())
                or not Path(config.session_file).is_absolute()):
            raise ValueError('Invalid Gradescope configuration')
        if config.not_before is not None:
            cutoff = datetime.fromisoformat(config.not_before)
            if cutoff.tzinfo is None:
                raise ValueError("Import cutoff requires timezone")
        return config


class GradescopeImporter:
    def __init__(self, service, config):
        self.service, self.config = service, config
        self.db = service.store.db
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS gradescope_assignments (
          account TEXT, course TEXT, assignment TEXT, task_id INTEGER NOT NULL,
          last_due TEXT, date_overridden INTEGER NOT NULL DEFAULT 0,
          PRIMARY KEY(account,course,assignment));
        CREATE TABLE IF NOT EXISTS gradescope_status (
          account TEXT PRIMARY KEY, last_success TEXT, last_attempt TEXT,
          error TEXT, counts TEXT);
        ''')

    def accept(self, snapshot):
        """Commit identity and task together. Never rewrite user-managed fields."""
        if not isinstance(snapshot, dict) or snapshot.get('version') != 1:
            raise ValueError('Unsupported assignment snapshot')
        courses = snapshot.get('courses')
        if not isinstance(courses, list) or len(courses) != len(self.config.courses):
            raise ValueError('Incomplete course snapshot')
        found, entries = set(), {}
        skipped = 0
        for course in courses:
            cid = course.get('id')
            if cid not in self.config.courses or cid in found:
                raise ValueError('Unexpected or repeated course')
            found.add(cid)
            assignments = course.get('assignments')
            if not isinstance(assignments, list) or len(assignments) > 5000:
                raise ValueError('Invalid assignments')
            for item in assignments:
                if not isinstance(item, dict):
                    raise ValueError('Invalid assignment')
                aid, title = item.get('id'), item.get('title')
                if not isinstance(title, str) or not title.strip() or len(title) > 2000:
                    raise ValueError('Invalid assignment title')
                if aid == '':
                    skipped += 1  # Never deduplicate by mutable title or row position.
                    continue
                if not isinstance(aid, str) or not re.fullmatch(r'[0-9]+', aid):
                    raise ValueError('Invalid assignment ID')
                due = item.get('due_date')
                if due is not None:
                    if not isinstance(due, str) or 'T' not in due:
                        raise ValueError('Deadline requires timestamp and timezone')
                    parsed = datetime.fromisoformat(due.replace('Z', '+00:00'))
                    if parsed.tzinfo is None:
                        raise ValueError('Deadline timezone missing')
                    due = parsed.astimezone(timezone.utc).isoformat()
                key = (cid, aid)
                if key in entries and entries[key] != (title, due):
                    raise ValueError('Conflicting assignment identity')
                entries[key] = (title, due)
        counts = {'added': 0, 'existing': 0, 'updated_dates': 0, 'missing_id': skipped, 'missing_due_date': sum(d is None for _, d in entries.values())}
        store = self.service.store
        with store.transaction():
            for (cid, aid), (title, due) in entries.items():
                if due is None:
                    continue  # Deadline is required; retry on later polls, never add an undated task.
                prior = self.db.execute('SELECT task_id,last_due,date_overridden FROM gradescope_assignments WHERE account=? AND course=? AND assignment=?',
                                        (self.config.account, cid, aid)).fetchone()
                if prior:
                    counts['existing'] += 1
                    task = store.get(prior['task_id'])
                    # Update only an unfinished task whose date still matches our
                    # previous source value. Preserve manual overrides and deletions.
                    overridden = bool(prior['date_overridden']) or bool(task and task.due_date != prior['last_due'])
                    if task and not task.done and not overridden and due != task.due_date:
                        store.set_date(task.id, due)
                        counts['updated_dates'] += 1
                    self.db.execute('UPDATE gradescope_assignments SET last_due=?,date_overridden=? WHERE account=? AND course=? AND assignment=?',
                                    (due, int(overridden), self.config.account, cid, aid))
                    continue
                if self.config.not_before and datetime.fromisoformat(due) < datetime.fromisoformat(self.config.not_before):
                    counts['before_cutoff'] = counts.get('before_cutoff', 0) + 1
                    continue
                task = store.add_task(self.config.user_id, title, self.config.courses[cid], due)
                self.db.execute('INSERT INTO gradescope_assignments(account,course,assignment,task_id,last_due) VALUES (?,?,?,?,?)',
                                (self.config.account, cid, aid, task.id, due))
                counts['added'] += 1
            now = datetime.now(timezone.utc).isoformat()
            self.db.execute('INSERT INTO gradescope_status VALUES (?,?,?,?,?) ON CONFLICT(account) DO UPDATE SET '
                            'last_success=excluded.last_success,last_attempt=excluded.last_attempt,error=NULL,counts=excluded.counts',
                            (self.config.account, now, now, None, json.dumps(counts)))
        if counts['added'] or counts['updated_dates']:
            self.service.sync_requested.set()
        return counts

    def failed(self):
        with self.service.store.transaction():
            self.db.execute('INSERT INTO gradescope_status(account,last_attempt,error) VALUES (?,?,?) '
                            'ON CONFLICT(account) DO UPDATE SET last_attempt=excluded.last_attempt,error=excluded.error',
                            (self.config.account, datetime.now(timezone.utc).isoformat(),
                             'Fetch failed; existing tasks retained. Check session/access and adapter.'))


async def fetch_snapshot(config):
    # No shell, passwords, login, submissions, or arbitrary command interpolation.
    bridge = Path(__file__).resolve().parents[1] / 'scripts' / 'gradescope_snapshot.py'
    process = await asyncio.create_subprocess_exec(
        config.python, str(bridge), config.session_file, *config.courses,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        stdin=asyncio.subprocess.DEVNULL)
    try:
        async with asyncio.timeout(90):
            chunks, size = [], 0
            while chunk := await process.stdout.read(65536):
                size += len(chunk)
                if size > MAX_OUTPUT:
                    raise ValueError('Assignment snapshot exceeds limit')
                chunks.append(chunk)
            await process.wait()
            if process.returncode:
                raise ValueError('Gradescope fetch failed')
        return json.loads(b''.join(chunks))
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def gradescope_worker(service, config, fetch=fetch_snapshot):
    importer = GradescopeImporter(service, config)
    while True:
        try:
            importer.accept(await fetch(config))
        except Exception:
            importer.failed()
            log.warning('Gradescope fetch failed; existing tasks preserved; check connection')
        await asyncio.sleep(config.interval)
