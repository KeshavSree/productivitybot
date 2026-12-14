"""Minimal async Notion API client for the task board.

The board is a Notion database with task properties:
  Task (title), Category (select), Done (checkbox), Date (date).
Viewing it as a Board grouped by Category gives one colored column per category.
"""

import aiohttp

from .categories import CATEGORIES, INBOX

API = "https://api.notion.com/v1"
VERSION = "2022-06-28"

TITLE_PROP = "Task"
CATEGORY_PROP = "Category"
DONE_PROP = "Done"
DATE_PROP = "Date"
SOURCE_PROP = "Charles ID"  # Existing Notion recovery property; not a display name.


def property_text(props, name, kind='rich_text'):
    return ''.join(x.get('plain_text', x.get('text', {}).get('content', ''))
                   for x in props.get(name, {}).get(kind, []))


def active_task(page):
    return (not page.get('archived') and not page.get('in_trash')
            and page.get('properties', {}).get(DONE_PROP, {}).get('checkbox') is False)


class NotionError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status, self.code = status, code

    @property
    def archived_page(self) -> bool:
        return (self.status == 400 and self.code == "validation_error"
                and "can't edit block that is archived" in str(self).casefold())


def category_options() -> list[dict]:
    opts = [{"name": c.name, "color": c.color} for c in CATEGORIES]
    return opts + [{"name": INBOX, "color": "gray"}]


class Notion:
    def __init__(self, token: str, database_id: str | None = None, session: aiohttp.ClientSession | None = None):
        self.token = token
        self.database_id = database_id
        self._session = session

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10), headers={
                "Authorization": f"Bearer {self.token}",
                "Notion-Version": VERSION,
                "Content-Type": "application/json",
            })
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def _req(self, method: str, path: str, json: dict | None = None) -> dict:
        http = await self._http()
        async with http.request(method, f"{API}{path}", json=json) as resp:
            data = await resp.json()
            if resp.status >= 400:
                raise NotionError(f"{resp.status} {data.get('code')}: {data.get('message')}",
                                  status=resp.status, code=data.get("code"))
            return data

    # ---- setup -----------------------------------------------------------------

    async def create_board(self, parent_page_id: str, title: str = "Tasks") -> str:
        data = await self._req("POST", "/databases", {
            "parent": {"type": "page_id", "page_id": parent_page_id},
            "title": [{"type": "text", "text": {"content": title}}],
            "is_inline": True,
            "properties": {
                TITLE_PROP: {"title": {}},
                CATEGORY_PROP: {"select": {"options": category_options()}},
                DONE_PROP: {"checkbox": {}},
                DATE_PROP: {"date": {}},
                SOURCE_PROP: {"rich_text": {}},
            },
        })
        self.database_id = data["id"]
        return data["id"]

    async def ensure_schema(self) -> None:
        """Add any category options that are missing (e.g. after editing categories.py)."""
        db = await self._req("GET", f"/databases/{self.database_id}")
        props = db["properties"]
        missing = [k for k in (TITLE_PROP, CATEGORY_PROP, DONE_PROP) if k not in props]
        if missing:
            raise NotionError(f"Database is missing properties {missing}; run scripts/setup_notion.py")
        if DATE_PROP in props and props[DATE_PROP].get("type") != "date":
            raise NotionError(f"{DATE_PROP} must be a Notion date property")
        if DATE_PROP not in props:
            await self._req("PATCH", f"/databases/{self.database_id}", {
                "properties": {DATE_PROP: {"date": {}}},
            })
        if SOURCE_PROP not in props:
            await self._req("PATCH", f"/databases/{self.database_id}", {
                "properties": {SOURCE_PROP: {"rich_text": {}}},
            })
        existing = {o["name"] for o in props[CATEGORY_PROP]["select"]["options"]}
        new = [o for o in category_options() if o["name"] not in existing]
        if new:
            await self._req("PATCH", f"/databases/{self.database_id}", {
                "properties": {CATEGORY_PROP: {"select": {
                    "options": props[CATEGORY_PROP]["select"]["options"] + new}}},
            })

    # ---- tasks -----------------------------------------------------------------

    async def categories(self) -> list[dict]:
        db = await self._req("GET", f"/databases/{self.database_id}")
        prop = db["properties"].get(CATEGORY_PROP, {})
        if "select" not in prop:
            raise NotionError("Category must be a Notion select property")
        return [{"name": option["name"], "color": option.get("color", "gray")}
                for option in prop["select"]["options"]]

    async def find_task(self, source_id: str) -> str | None:
        """Recover a successful creation whose response was lost before local save."""
        data = await self._req("POST", f"/databases/{self.database_id}/query", {
            "filter": {"property": SOURCE_PROP, "rich_text": {"equals": source_id}},
            "page_size": 1,
        })
        return data["results"][0]["id"] if data["results"] else None

    async def add_task(self, content: str, category: str, source_id: str | None = None,
                       *, shared_url: str | None = None, note: str = "") -> str:
        properties = {
            TITLE_PROP: {"title": [{"text": {"content": content[:2000]}}]},
            CATEGORY_PROP: {"select": {"name": category}},
            DONE_PROP: {"checkbox": False},
        }
        if source_id:
            properties[SOURCE_PROP] = {"rich_text": [{"text": {"content": source_id}}]}
        payload = {"parent": {"database_id": self.database_id}, "properties": properties}
        if shared_url:
            blocks = [{"type": "paragraph", "paragraph": {"rich_text": [
                {"type": "text", "text": {"content": shared_url, "link": {"url": shared_url}}}
            ]}}]
            for i in range(0, len(note), 2000):
                blocks.append({"type": "paragraph", "paragraph": {"rich_text": [
                    {"type": "text", "text": {"content": note[i:i+2000]}}
                ]}})
            payload["children"] = blocks
        data = await self._req("POST", "/pages", payload)
        return data["id"]

    async def update_task(self, page_id: str, category: str, done: bool) -> None:
        await self._req("PATCH", f"/pages/{page_id}", {"properties": {
            CATEGORY_PROP: {"select": {"name": category}},
            DONE_PROP: {"checkbox": done},
        }})

    async def set_category(self, page_id: str, category: str) -> None:
        await self._req("PATCH", f"/pages/{page_id}", {
            "properties": {CATEGORY_PROP: {"select": {"name": category}}}})

    async def set_done(self, page_id: str, done: bool = True) -> None:
        await self._req("PATCH", f"/pages/{page_id}", {
            "properties": {DONE_PROP: {"checkbox": done}}})

    async def archive(self, page_id: str) -> None:
        await self._req("PATCH", f"/pages/{page_id}", {"archived": True})

    async def set_content(self, page_id: str, content: str) -> None:
        await self._req("PATCH", f"/pages/{page_id}", {"properties": {
            TITLE_PROP: {"title": [{"text": {"content": content[:2000]}}]},
        }})

    async def set_date(self, page_id: str, due_date: str | None) -> None:
        await self._req("PATCH", f"/pages/{page_id}", {"properties": {
            DATE_PROP: {"date": {"start": due_date} if due_date else None},
        }})
