import asyncio
from copy import deepcopy
from datetime import datetime
from types import SimpleNamespace
import pytest
from tara.store import Store
from tara.today import due_today, route_today

NOW = datetime.fromisoformat('2026-10-30T03:59:00+00:00')


@pytest.mark.parametrize('value,expected', [
    ('2026-10-29', True), ('2026-10-30', False),
    ('2026-10-30T03:59:00Z', True), ('2026-10-30T04:00:00Z', False),
    ('2026-10-28', False), (None, False), ('invalid', False),
    ('2026-10-29T12:00:00', False),
])
def test_local_day(value, expected):
    assert due_today(value, NOW) is expected


def test_dst_day_boundary():
    now = datetime.fromisoformat('2026-11-02T04:59:00Z')
    assert due_today('2026-11-01', now)
    assert not due_today('2026-11-02T05:00:00Z', now)


def page(id, done=False):
    return {'id': id, 'properties': {'Done': {'checkbox': done},
        'Date': {'date': {'start': '2026-10-29'}},
        'Category': {'select': {'name': 'CS 373'}}}}


class Notion:
    database_id = 'board'
    def __init__(self):
        self.pages = {'p1': page('p1'), 'p2': page('p2')}
        self.patches = []
        self.fail = False
        self.complete_on_get = False
    async def _req(self, method, path, query=None):
        if method == 'GET':
            result = deepcopy(self.pages[path.split('/')[-1]])
            if self.complete_on_get: result['properties']['Done']['checkbox'] = True
            return result
        first = 'start_cursor' not in query
        return {'results': [deepcopy(self.pages['p1' if first else 'p2'])],
                'has_more': first, 'next_cursor': 'second' if first else None}
    async def set_category(self, id, category):
        self.pages[id]['properties']['Category']['select']['name'] = category
        self.patches.append((id, category))
        if self.fail:
            self.fail = False
            raise TimeoutError('Response lost after successful write')


async def test_pagination_retry_local_mirror_and_idempotence(tmp_path):
    store = Store(tmp_path/'db')
    task = store.add_task(1, 'Synthetic', 'CS 373', '2026-10-29')
    store.set_notion_page(task.id, 'p1')
    n = Notion()
    service = SimpleNamespace(store=store, notion=n, _sync_lock=asyncio.Lock())
    # Pending local edits are never overwritten.
    assert await route_today(service, NOW) == 1
    assert store.get(task.id).category == 'CS 373'
    store.db.execute('DELETE FROM notion_sync'); store.db.commit()
    n.fail = True
    with pytest.raises(TimeoutError): await route_today(service, NOW)
    assert await route_today(service, NOW) == 0
    assert store.get(task.id).category == 'Today'
    assert n.patches == [('p2','Today'), ('p1','Today')]
    assert store.get(task.id).due_date == '2026-10-29'
    assert not store.get(task.id).done
    store.close()


async def test_completion_recheck_prevents_move(tmp_path):
    store = Store(tmp_path/'db'); n = Notion(); n.complete_on_get = True
    assert await route_today(SimpleNamespace(store=store, notion=n, _sync_lock=asyncio.Lock()), NOW) == 0
    assert not n.patches
    store.close()
