
import pytest

from tara.core import TaskService
from tara.notion import Notion, property_text
from tara.reels import enrich_next, find_reel
from tara.store import Store
from tara.task_gate import rule_decision
from test_core_and_notion import fake

URL = "https://www.instagram.com/reel/Ab_-42/"
SHARED = URL + "?s=example"


@pytest.mark.parametrize("url", ["https://othersite.example/reel/Ab/", "https://www.instagram.com.other/reel/Ab/",
    "https://www.instagram.com@elsewhere.example/reel/Ab/", "https://instagram.com/p/Ab/",
    "https://instagram.com/reel/Ab/extra", "https://example.com/?redirect=https://instagram.com/reel/Ab/"])
def test_only_reel_permalinks(url):
    assert find_reel(url) is None


@pytest.mark.parametrize("entry", ["mac", "discord", "siri"])
async def test_capture_receipt_then_enrich(entry, fake):
    notion = Notion("secret")
    with_store = Store(":memory:")
    service = TaskService(with_store, notion)
    try:
        await notion.create_board("test")
        note = "Make this on Friday"
        text = f"{note} <{SHARED}>"
        if entry == "discord":
            await service.add_from_text(1, text)
        else:
            for _ in range(2):
                await service.handle_text(1, text, "key", speech=entry=="siri", add_only=entry=="mac", sync=False)
            fake.lose_create_response = True
            await service.sync_pending()
            await service.sync_pending()
        page, = fake.pages.values()
        assert property_text(page["properties"], "Task", "title") == URL
        assert rule_decision(URL) is False
        assert page["children"][0]["paragraph"]["rich_text"][0]["text"]["link"]["url"] == SHARED
        assert page["children"][1]["paragraph"]["rich_text"][0]["text"]["content"] == note
        assert not await enrich_next(with_store, notion)
        title = "Make the Reel’s pasta on Friday"
        with with_store.transaction():
            with_store.db.execute("UPDATE reel_jobs SET title=?", (title,))
        assert await enrich_next(with_store, notion)
        assert not await enrich_next(with_store, notion)
        assert with_store.get(1).content == property_text(page["properties"], "Task", "title") == title
    finally:
        await notion.close()
        with_store.close()


async def test_retry_on_restart_and_manual_edit(fake, tmp_path):
    notion = Notion("secret")
    db_path = tmp_path/"tasks.db"
    store = Store(db_path)
    try:
        await notion.create_board("test")
        service = TaskService(store, notion)
        await service.add_from_text(1, URL)
        fake.fail_patch = True
        title = "A piece for two violins"
        with store.transaction():
            store.db.execute("UPDATE reel_jobs SET title=?", (title,))
        assert await enrich_next(store, notion, now=lambda: 0)
        assert not await enrich_next(store, notion, now=lambda: 5)
        store.close()
        store = Store(db_path)
        fake.fail_patch = False
        await enrich_next(store, notion, now=lambda: 65)
        assert store.get(1).content == title
        await TaskService(store, notion).add_from_text(1, URL)
        with store.transaction():
            store.db.execute("UPDATE reel_jobs SET title=? WHERE task_id=2", ("Model title",))
        await notion.set_content("page2", "My own title")
        await enrich_next(store, notion)
        assert property_text(fake.pages["page2"]["properties"], "Task", "title") == "My own title"
    finally:
        store.close()
        await notion.close()


async def test_child_has_no_api_key(tmp_path, monkeypatch):
    import sys
    from tara.reel_media import command
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    monkeypatch.setenv("CODEX_API_KEY", "synthetic")
    await command(sys.executable, "-c",
                  "import os; assert not {'OPENAI_API_KEY','CODEX_API_KEY'} & os.environ.keys()",
                  cwd=tmp_path)
