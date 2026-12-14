"""Durable enrichment of links captured through Tara's normal task inputs."""
import logging
import re
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

from .notion import SOURCE_PROP, TITLE_PROP, active_task, property_text

log = logging.getLogger(__name__)
URL = re.compile(r"(?<![^\s<(])https://[^\s<>]+", re.I)
REEL_PATH = re.compile(r"/reels?/([a-zA-Z0-9_-]{1,64})/?")


@dataclass(frozen=True)
class Reel:
    url: str
    shared_url: str
    note: str


def find_reel(text):
    matches = list(URL.finditer(text))
    if len(matches) != 1:
        return None
    match = matches[0]
    shared = match.group().rstrip(").,!?")
    try:
        parts = urlsplit(shared)
    except ValueError:
        return None
    path = REEL_PATH.fullmatch(parts.path)
    if parts.netloc.lower() not in {"www.instagram.com", "instagram.com"} or not path or len(shared) > 2000:
        return None
    note = (text[:match.start()].rstrip("<( ") + " " + text[match.end():].lstrip(">) ")).strip()
    return Reel(f"https://www.instagram.com/reel/{path[1]}/", shared, note)


async def enrich_next(store, notion, now=time.time):
    db = store.db
    job = db.execute("""SELECT j.*, t.notion_page_id FROM reel_jobs j JOIN tasks t ON j.task_id=t.id
        WHERE j.finished=0 AND j.title IS NOT NULL AND j.next_try<=? AND t.notion_page_id IS NOT NULL
        ORDER BY j.next_try, j.task_id LIMIT 1""", (now(),)).fetchone()
    if job is None:
        return False
    task_id = job["task_id"]
    page_id = job["notion_page_id"]
    title = job["title"]

    async def current_title():
        task = store.get(task_id)
        if not task or task.done or task.content != job["url"] or task.notion_page_id != page_id:
            return None
        page = await notion._req("GET", f"/pages/{page_id}")
        props = page.get("properties", {})
        if not active_task(page) or property_text(props, SOURCE_PROP) != store.source_id(task_id):
            return None
        return property_text(props, TITLE_PROP, "title")

    try:
        current = await current_title()
        if current == job["url"]:
            await notion.set_content(page_id, title)
            current = title
        with store.transaction():
            if title and current == title:
                db.execute("UPDATE tasks SET content=? WHERE id=? AND content=?", (title, task_id, job["url"]))
            db.execute("UPDATE reel_jobs SET finished=1 WHERE task_id=?", (task_id,))
    except Exception as exc:
        # Remote error bodies may contain signed URLs or user media. Log only the class.
        log.warning("Reel job %s deferred (%s)", task_id, type(exc).__name__)
        delay = min(86400, 60 * 2 ** min(job["attempts"], 11))
        with store.transaction():
            db.execute("UPDATE reel_jobs SET attempts=attempts+1,next_try=? WHERE task_id=?",
                       (now()+delay, task_id))
    return True

