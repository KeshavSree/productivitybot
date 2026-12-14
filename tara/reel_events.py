"""Signed MCP event delivery with TLS hostname verification and public-only DNS resolution."""

import base64
import hashlib
import hmac
import ipaddress
import json
import secrets
import socket
import time
from urllib.parse import urlsplit

import aiohttp


def signing_key(secret):
    if not isinstance(secret, str) or not secret.startswith("whsec_"):
        raise ValueError("Invalid signing secret")
    key = base64.b64decode(secret[6:], validate=True)
    if not 24 <= len(key) <= 64:
        raise ValueError("Invalid signing secret length")
    return key


def callback_host(url):
    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError("Invalid callback URL")
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (
        parts.scheme != "https"
        or parts.port not in (None, 443)
        or parts.username is not None
        or parts.password is not None
        or parts.fragment
        or not host
        or not host.isascii()
        or any(c in url for c in "\\\r\n\t ")
    ):
        raise ValueError("Invalid callback URL")
    # Always go through the resolver below, including during subscription verification.
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if (
            all(
                label
                and not label.startswith("-")
                and not label.endswith("-")
                and label.replace("-", "").isalnum()
                for label in host.split(".")
            )
            and not host[-1].isdigit()
        ):
            return host
    raise ValueError("Expected a public DNS hostname")


class PublicResolver(aiohttp.resolver.ThreadedResolver):
    async def resolve(self, host, port=0, family=socket.AF_INET):
        results = await super().resolve(host, port, family)
        for record in results:
            ip = ipaddress.ip_address(record["host"])
            if (
                not ip.is_global
                or ip.is_multicast
                or (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo))
            ):
                raise ValueError("Callback resolved outside the public network")
        return results


async def deliver(url, secret, subscription, event_id, event):
    callback_host(url)
    body = json.dumps(event, separators=(",", ":")).encode()
    timestamp = str(int(time.time()))
    signed = event_id.encode() + b"." + timestamp.encode() + b"." + body
    keys = secret if isinstance(secret, list) else [secret]
    signature = " ".join(
        "v1," + base64.b64encode(hmac.digest(signing_key(key), signed, hashlib.sha256)).decode()
        for key in keys
    )
    headers = {
        "webhook-id": event_id,
        "webhook-timestamp": timestamp,
        "webhook-signature": signature,
        "X-MCP-Subscription-Id": subscription,
        "Content-Type": "application/json",
    }
    connector = aiohttp.TCPConnector(resolver=PublicResolver(), use_dns_cache=False)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=10)) as session:
        async with session.post(url, headers=headers, data=body, allow_redirects=False) as response:
            if event.get("type") == "verification":
                raw = bytearray()
                async for chunk in response.content.iter_chunked(4096):
                    raw.extend(chunk)
                    if len(raw) > 4096:
                        raise ValueError("Oversized verification response")
                if not (
                    200 <= response.status < 300
                    and len(raw) <= 4096
                    and secrets.compare_digest(str(json.loads(raw).get("challenge", "")), event["challenge"])
                ):
                    raise ValueError("Callback verification failed")
            return response.status
