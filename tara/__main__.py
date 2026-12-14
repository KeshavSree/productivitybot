"""Run Discord and the phone API together: python -m tara."""

import asyncio
import logging
import os
import signal
from pathlib import Path

from aiohttp import web
from dotenv import load_dotenv

from .api import CaptureConfig, create_app
from .email_api import EmailConfig, install_email_api
from .bot import Tara, env_ids, env_int
from .core import TaskService
from .notion import Notion
from .store import Store
from .siri_log import siri_worker
from .gradescope import GradescopeConfig, gradescope_worker
from .today import route_today

log = logging.getLogger(__name__)


async def sync_worker(service: TaskService, interval: float = 30):
    """Retry at startup, on local changes, and periodically after outages."""
    while True:
        service.sync_requested.clear()
        try:
            await service.sync_pending()
        except Exception:
            log.exception("Background sync failed; will retry")
        try:
            await route_today(service)
        except Exception:
            log.warning("Due-today routing failed; will retry", exc_info=False)
        try:
            await asyncio.wait_for(service.sync_requested.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


async def run() -> None:
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        raise ValueError("DISCORD_TOKEN is not set. Copy .env.example to .env and fill it in.")
    config = CaptureConfig.from_env()
    gradescope_config = GradescopeConfig.from_env()
    notion = None
    if os.getenv("NOTION_TOKEN") and os.getenv("NOTION_DATABASE_ID"):
        notion = Notion(os.environ["NOTION_TOKEN"], os.environ["NOTION_DATABASE_ID"])
    else:
        log.warning("Notion is not configured; tasks will only be saved locally")
    # Storage identity stays stable through the package/display-name rename.
    store = Store(Path(os.getenv("DATA_DIR", "./data")) / "charles.db")
    service = TaskService(store, notion)
    await service.refresh_categories()
    trigger = os.getenv("TRIGGER_WORD", "t").strip()
    if trigger.lower() in {"c", "k"}:
        trigger = "t"  # Migrate older Railway settings without a dashboard edit.
    bot = Tara(service, env_int("TASK_CHANNEL_ID"), env_ids("ALLOWED_USER_IDS"), env_int("GUILD_ID"),
               trigger)
    app = create_app(service, config)
    install_email_api(app, EmailConfig.from_env(), Path(os.getenv("DATA_DIR", "./data")) / "email.sqlite3")
    hooks = None
    if mode := os.getenv('TARA_RATING_TRIGGER'):
        from .rating_webhooks import RatingHooks, ROUTE
        if not notion or not os.getenv('TARA_RATING_HISTORY'):
            raise ValueError('Task webhooks require the configured task board and rating history')
        hooks = RatingHooks(Path(os.getenv('DATA_DIR', './data')), notion.database_id,
                            os.environ['TARA_RATING_SOURCE'], os.environ['TARA_RATING_INTEGRATION'],
                            os.environ['TARA_RATING_WORKSPACE'], mode)
        app.router.add_post(ROUTE, hooks.handle)
    reel_work = None
    if notion and (origin := os.getenv("TARA_REEL_WORK_ORIGIN")):
        from .reel_work import Work
        reel_work = Work(service, Path(os.getenv("DATA_DIR", "./data")), origin, os.environ["CAPTURE_USER_ID"])
        reel_work.install(app)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=15)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    tasks = []
    try:
        await runner.setup()
        await web.TCPSite(runner, os.getenv("HTTP_HOST", "0.0.0.0"), int(os.getenv("PORT", "8080"))).start()
        log.info("HTTP server ready; phone capture %s", "enabled" if config else "disabled")
        async with bot:
            bot_task = asyncio.create_task(bot.start(token), name="discord")
            sync_task = asyncio.create_task(sync_worker(service), name="notion-sync")
            siri_task = asyncio.create_task(siri_worker(bot, service), name="siri-log")
            stop_task = asyncio.create_task(stop.wait(), name="shutdown")
            tasks = [bot_task, sync_task, siri_task, stop_task]
            if rating_history := os.getenv("TARA_RATING_HISTORY"):
                from .task_ratings import task_rating_worker
                tasks.append(asyncio.create_task(task_rating_worker(
                    service, rating_history, Path(os.getenv("DATA_DIR", "./data")), hooks
                ), name="task-ratings"))
            elif assessment_config := os.getenv("AUTOMATION_ASSESSMENT_CONFIG"):
                from .automation_assessment import assessment_worker
                tasks.append(asyncio.create_task(assessment_worker(
                    service, assessment_config,
                    Path(os.getenv("DATA_DIR", "./data")) / "automation-assessments.sqlite3"
                ), name="automation-assessment"))
            if reel_work:
                tasks.append(asyncio.create_task(reel_work.run(), name="reel-work"))
            if gradescope_config:
                tasks.append(asyncio.create_task(gradescope_worker(service, gradescope_config), name="gradescope"))
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if bot_task in done:
                await bot_task  # Fail visibly on invalid Discord credentials/startup errors.
            if sync_task in done:
                await sync_task
            if siri_task in done:
                await siri_task
    finally:
        # Drain captures before stopping sync or closing the shared database.
        await runner.cleanup()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if not bot.is_closed():
            await bot.close()
        if hooks is not None:
            hooks.close()
        if notion:
            await notion.close()
        store.close()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        asyncio.run(run())
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
