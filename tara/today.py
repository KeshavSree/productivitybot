"""Deterministic due-today routing; no language model or UI automation."""
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

LOCAL_ZONE = ZoneInfo('America/Indianapolis')


def due_today(value, now):
    if not isinstance(value, str):
        return False
    try:
        if len(value) == 10:
            day = date.fromisoformat(value)
        else:
            instant = datetime.fromisoformat(value.replace('Z', '+00:00'))
            if instant.tzinfo is None:
                return False
            day = instant.astimezone(LOCAL_ZONE).date()
        return day == now.astimezone(LOCAL_ZONE).date()
    except ValueError:
        return False


def eligible(page, now):
    props = page.get('properties', {})
    return (not page.get('archived') and not page.get('in_trash')
            and props.get('Done', {}).get('checkbox') is False
            and due_today((props.get('Date', {}).get('date') or {}).get('start'), now))


async def route_today(service, now=None):
    """Scan the existing task board, including tasks created directly in Notion.

    Only Category is patched. Never move yesterday's tasks out of Today.
    Local pending edits take precedence until the existing outbox drains.
    Failed/uncertain writes are safe to retry on the next scan.
    """
    if service.notion is None:
        return 0
    now = now or datetime.now(timezone.utc)
    moved, cursor, seen = 0, None, set()
    async with service._sync_lock:
        while True:
            query = {'page_size': 100, 'filter': {'and': [
                {'property': 'Done', 'checkbox': {'equals': False}},
                {'property': 'Date', 'date': {'is_not_empty': True}},
            ]}}
            if cursor:
                query['start_cursor'] = cursor
            batch = await service.notion._req('POST', f'/databases/{service.notion.database_id}/query', query)
            for candidate in batch['results']:
                if not eligible(candidate, now):
                    continue
                page_id = candidate['id']
                row = service.store.db.execute('SELECT id FROM tasks WHERE notion_page_id=?', (page_id,)).fetchone()
                if row and service.store.db.execute('SELECT 1 FROM notion_sync WHERE task_id=?', (row['id'],)).fetchone():
                    continue
                # Recheck a candidate immediately before updating it.
                page = await service.notion._req('GET', f'/pages/{page_id}')
                if not eligible(page, now):
                    continue
                category = (page['properties'].get('Category', {}).get('select') or {}).get('name')
                if category != 'Today':
                    await service.notion.set_category(page_id, 'Today')
                    moved += 1
                if row:
                    # Mirror routing locally without queuing a broad update that
                    # could overwrite a completion or date edited in Notion.
                    with service.store.transaction():
                        service.store.db.execute('UPDATE tasks SET category=? WHERE id=?', ('Today', row['id']))
            if not batch.get('has_more'):
                return moved
            cursor = batch.get('next_cursor')
            if not cursor or cursor in seen:
                raise ValueError('Invalid Notion pagination')
            seen.add(cursor)
