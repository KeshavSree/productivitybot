"""Opt-in hosted inbox summaries. No task parsing, credentials, or setup on import."""
import asyncio
import hashlib
import hmac
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import web
from .email_bridge import EmailNotion, Mirror, parse_summary

MAILBOX = 'ksreekan@purdue.edu'
DESTINATION = 'dc3f962c-b057-457e-91b6-e7b1d94a6db2'
ORIGIN = 'chrome-extension://nohfennnkffjbgmhipaaacbemfbpihef'


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@dataclass
class EmailConfig:
    notion_token: str
    pairing_hash: str
    pairing_expires: float

    @classmethod
    def from_env(cls):
        token = os.getenv('EMAIL_NOTION_TOKEN')
        if not token:
            return None
        return cls(token, os.getenv('EMAIL_PAIR_CODE_SHA256', ''),
                   float(os.getenv('EMAIL_PAIR_EXPIRES_AT', '0')))


class EmailQueue:
    def __init__(self, path, config, notion):
        self.config = config
        # Restrict the new mailbox outbox before SQLite opens it.
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(descriptor)
        self.mirror = Mirror(path, DESTINATION, MAILBOX, notion)
        self.db = self.mirror.db
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS email_devices (hash TEXT PRIMARY KEY, revoked INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS email_claims (code_hash TEXT PRIMARY KEY, device_hash TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS email_outbox (id TEXT PRIMARY KEY, payload TEXT NOT NULL, error TEXT);
        CREATE TABLE IF NOT EXISTS email_receipts (id TEXT PRIMARY KEY, first_seen TEXT);
        ''')
        # Existing checkpoints have no per-entry receipt time. Mark them unknown
        # rather than assigning upgrade time when a duplicate arrives.
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO email_receipts SELECT id,NULL FROM messages WHERE scope=?', (self.mirror.scope,))
            self.db.execute('INSERT OR IGNORE INTO email_receipts SELECT id,NULL FROM email_outbox')
        self.last_attempt = 0.0

    def pair(self, code, credential):
        if not isinstance(code, str) or not isinstance(credential, str) or not re.fullmatch('[a-f0-9]{64}', credential):
            raise ValueError('Invalid pairing input')
        code_hash, device_hash = digest(code), digest(credential)
        if not self.config.pairing_hash or not hmac.compare_digest(code_hash, self.config.pairing_hash) or time.time() >= self.config.pairing_expires:
            raise ValueError('Pairing code invalid or expired')
        with self.db:
            claim = self.db.execute('SELECT device_hash FROM email_claims WHERE code_hash=?', (code_hash,)).fetchone()
            if claim and claim[0] != device_hash:
                raise ValueError('Pairing code already used')
            device = self.db.execute('SELECT revoked FROM email_devices WHERE hash=?', (device_hash,)).fetchone()
            if device and device[0]:
                raise ValueError('Device revoked')
            self.db.execute('INSERT OR IGNORE INTO email_devices(hash) VALUES (?)', (device_hash,))
            self.db.execute('INSERT OR IGNORE INTO email_claims VALUES (?,?)', (code_hash, device_hash))
        return device_hash

    def authorized(self, credential):
        row = self.db.execute('SELECT revoked FROM email_devices WHERE hash=?', (digest(credential),)).fetchone()
        return bool(row and not row[0])

    def revoke(self, device_hash):
        with self.db:
            self.db.execute('UPDATE email_devices SET revoked=1 WHERE hash=?', (device_hash,))

    def accept(self, body):
        if not isinstance(body, dict):
            raise ValueError('Expected object')
        if body.get('confirm_mailbox') != MAILBOX or body.get('confirm_destination') != DESTINATION:
            raise ValueError('Mailbox/destination mismatch')
        items = body.get('messages')
        if not isinstance(items, list) or not 1 <= len(items) <= 20:
            raise ValueError('Expected 1–20 summaries')
        if any(not isinstance(item, dict) or not isinstance(item.get('source'), str) for item in items):
            raise ValueError('Fingerprint required')
        parsed = [parse_summary(item, MAILBOX) for item in items]
        if self.db.execute('SELECT count(*) FROM email_outbox').fetchone()[0] >= 5000:
            raise ValueError('Server queue full; retain local queue')
        with self.db:
            for message in parsed:
                self.db.execute('INSERT OR IGNORE INTO email_receipts VALUES (?,?)',
                                (message['id'], datetime.now(timezone.utc).isoformat(timespec='milliseconds')))
                done = self.db.execute('SELECT state FROM messages WHERE scope=? AND id=?', (self.mirror.scope, message['id'])).fetchone()
                if not done or done[0] != 'done':
                    self.db.execute('INSERT OR IGNORE INTO email_outbox VALUES (?,?,NULL)', (message['id'], json.dumps(message)))
        return {'accepted': [item['source'] for item in items], 'durable': True}

    def status(self):
        return {**self.mirror.status(), 'pending_delivery': self.db.execute('SELECT count(*) FROM email_outbox').fetchone()[0],
                'delivery_errors': self.db.execute('SELECT count(*) FROM email_outbox WHERE error IS NOT NULL').fetchone()[0]}

    async def deliver(self):
        for key, payload in self.db.execute('SELECT id,payload FROM email_outbox LIMIT 20').fetchall():
            try:
                message = json.loads(payload)
                receipt = self.db.execute('SELECT first_seen FROM email_receipts WHERE id=?', (key,)).fetchone()
                message['first_seen'] = receipt[0] if receipt else None
                message['first_seen_source'] = ('Tara service receipt (arrival proxy)' if message['first_seen']
                                                else 'Unknown legacy receipt; backfill required')
                await self.mirror.sync([message])
            except Exception:
                with self.db:
                    self.db.execute('UPDATE email_outbox SET error=? WHERE id=?', ('Delivery pending; reconciliation or retry required', key))
            else:
                with self.db:
                    self.db.execute('DELETE FROM email_outbox WHERE id=?', (key,))


def install_email_api(app, config, path, notion=None):
    """Disabled unless separately configured. Existing task routes are unchanged."""
    if config is None:
        return
    queue = EmailQueue(path, config, notion or EmailNotion(config.notion_token, DESTINATION))

    @web.middleware
    async def guard(request, handler):
        if not request.path.startswith('/email/'):
            return await handler(request)
        # Privileged extension GETs can omit Origin. Status still requires the
        # paired device bearer below; POST pairing/ingest retain exact-origin checks.
        origin = request.headers.get('Origin')
        originless_status = origin is None and request.method == 'GET' and request.path == '/email/status'
        if origin != ORIGIN and not originless_status:
            return web.json_response({'error': 'Forbidden origin'}, status=403)
        headers = {'Access-Control-Allow-Origin': ORIGIN, 'Vary': 'Origin', 'Cache-Control': 'no-store'}
        if request.method == 'OPTIONS':
            return web.Response(headers={**headers, 'Access-Control-Allow-Headers': 'Authorization, Content-Type',
                                         'Access-Control-Allow-Methods': 'GET, POST, OPTIONS'})
        # Email batches have their own bounded size; task capture retains its original limit.
        request = request.clone(client_max_size=2 * 1024 * 1024)
        if request.path != '/email/pair' and (not request.headers.get('Authorization', '').startswith('Bearer ') or not queue.authorized(request.headers.get('Authorization', '')[7:])):
            return web.json_response({'error': 'Pairing required or device revoked'}, status=401, headers=headers)
        try:
            response = await handler(request)
        except sqlite3.Error:
            response = web.json_response({'error': 'Durable storage unavailable; retry with local queue intact'}, status=503)
        except (ValueError, TypeError, KeyError):
            response = web.json_response({'error': 'Invalid request, scope, or pairing code'}, status=400)
        response.headers.update(headers)
        return response
    app.middlewares.append(guard)

    async def pair(request):
        if time.monotonic() - queue.last_attempt < 1:
            return web.json_response({'error': 'Try pairing again shortly'}, status=429)
        queue.last_attempt = time.monotonic()
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError('Expected object')
        device = queue.pair(data.get('code'), data.get('credential'))
        return web.json_response({'device_id': device, 'mailbox': MAILBOX, 'destination': DESTINATION})

    async def accept(request):
        return web.json_response(queue.accept(await request.json()), status=202)

    async def status(request):
        return web.json_response({**queue.status(), 'device_id':digest(request.headers.get('Authorization', '')[7:])})

    async def lifecycle(app):
        async def worker():
            while True:
                try:
                    await queue.deliver()
                except sqlite3.Error:
                    pass  # Keep worker alive through transient storage failures; no payload logging.
                await asyncio.sleep(30)
        task = asyncio.create_task(worker())
        yield
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await queue.mirror.notion.close()
        queue.db.close()
    app.cleanup_ctx.append(lifecycle)
    app.router.add_post('/email/pair', pair)
    app.router.add_post('/email/summaries', accept)
    app.router.add_get('/email/status', status)
    app.router.add_route('OPTIONS', '/email/{tail:.*}', status)


def main():
    """Administrator-only revocation; accepts a public device ID, never a secret."""
    import argparse
    parser = argparse.ArgumentParser(description='Revoke one paired email device without deleting queued delivery.')
    parser.add_argument('--database', required=True)
    parser.add_argument('--revoke-device', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[a-f0-9]{64}', args.revoke_device):
        parser.error('Expected the device ID hash, not the browser credential')
    path = Path(args.database).resolve()
    if not path.is_file():
        parser.error('Existing email database required')
    with sqlite3.connect(path) as db:
        cursor = db.execute('UPDATE email_devices SET revoked=1 WHERE hash=?', (args.revoke_device,))
        print('Device revoked.' if cursor.rowcount else 'No matching device.')


if __name__ == '__main__':
    main()
