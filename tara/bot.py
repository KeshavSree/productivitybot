"""Tara: the Discord side. Messages and slash commands in, buttons and menus out."""

import logging
import os
import re

import discord
from discord import app_commands
from discord.ext import commands

from .categories import BY_NAME, CATEGORIES, INBOX, lookup
from .core import Added, TaskService, completion_text
from .store import Task

log = logging.getLogger(__name__)

EMOJI = {"blue": "🟦", "green": "🟩", "purple": "🟪", "orange": "🟧", "pink": "🩷", "red": "🟥", "gray": "⬜"}
def all_categories() -> list[str]:
    return [c.name for c in CATEGORIES] + [INBOX]


async def category_autocomplete(interaction: discord.Interaction, current: str):
    return [app_commands.Choice(name=n[:100], value=n) for n in all_categories()
            if len(n) <= 100 and current.casefold() in n.casefold()][:25]


def checked_category(name: str) -> str:
    category = lookup(name)
    if not category:
        raise ValueError("Unknown category. Choose one of the suggestions or use /categories.")
    return category.name


def emoji(category: str) -> str:
    c = BY_NAME.get(category.lower())
    return EMOJI[c.color] if c else EMOJI["gray"]


def short(text: str, n: int = 90) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def service(interaction: discord.Interaction) -> TaskService:
    return interaction.client.service  # type: ignore[attr-defined]


def grouped_embed(title: str, tasks: list[Task], footer: str | None = None) -> discord.Embed:
    embed = discord.Embed(title=title, color=discord.Color.blurple())
    by_cat: dict[str, list[Task]] = {}
    for t in tasks:
        by_cat.setdefault(t.category, []).append(t)
    visible = [cat for cat in dict.fromkeys(all_categories() + list(by_cat)) if cat in by_cat]
    for cat in visible[:25]:
        if cat in by_cat:
            lines = "\n".join(f"• #{t.id} {short(t.content, 180)}" for t in by_cat[cat])
            embed.add_field(name=f"{emoji(cat)} {cat}", value=lines[:min(1024, 4000 // len(visible[:25]))], inline=False)
    if len(visible) > 25:
        footer = (footer + ". " if footer else "") + "Showing 25 categories; use /list category to view others."
    if not tasks:
        embed.description = "Nothing here."
    if footer:
        embed.set_footer(text=footer)
    return embed


# ---- components (custom ids carry task ids, so they keep working after a restart) ----

async def _check(interaction: discord.Interaction) -> bool:
    if interaction.client.is_allowed(interaction.user):  # type: ignore[attr-defined]
        return True
    await interaction.response.send_message("Sorry, this is a private todo bot.", ephemeral=True)
    return False


def category_options(current: str | None = None) -> list[discord.SelectOption]:
    names = [n for n in all_categories() if len(n) <= 100]
    if len(names) > 25:
        # All categories remain reachable through autocomplete and reply feedback.
        names = list(dict.fromkeys(([current] if current in names else []) + [INBOX] + names[::-1]))[:25]
    return [discord.SelectOption(label=n, value=n, emoji=emoji(n), default=(n == current)) for n in names]


class CategorySelect(discord.ui.DynamicItem[discord.ui.Select], template=r"(?:tara|kira|charles):cat:(?P<task>\d+)"):
    """Pick a category for one task. Picking teaches the classifier."""

    def __init__(self, task_id: int, placeholder: str = "Move to…", current: str | None = None):
        super().__init__(discord.ui.Select(
            custom_id=f"tara:cat:{task_id}", placeholder=placeholder,
            options=category_options(current)))
        self.task_id = task_id

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await _check(interaction)

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls(int(match["task"]))

    async def callback(self, interaction: discord.Interaction):
        task = await service(interaction).move(self.task_id, self.item.values[0])
        if not task:
            return await interaction.response.send_message("That task no longer exists.", ephemeral=True)
        await interaction.response.send_message(
            f"Moved **{short(task.content)}** to {emoji(task.category)} **{task.category}**. I'll remember that.",
            ephemeral=True)


class FixPicker(discord.ui.DynamicItem[discord.ui.Select], template=r"(?:tara|kira|charles):fix:(?P<ids>[\d,]+)"):
    """Pick one of the listed tasks, then get a category menu for it."""

    def __init__(self, tasks: list[Task] | list[int], placeholder: str = "Wrong category? Pick a task to fix"):
        ids = [t.id if isinstance(t, Task) else t for t in tasks]
        opts = [discord.SelectOption(label=short(t.content), value=str(t.id), emoji=emoji(t.category))
                for t in tasks if isinstance(t, Task)] or [discord.SelectOption(label=str(i), value=str(i)) for i in ids]
        super().__init__(discord.ui.Select(
            custom_id=f"tara:fix:{','.join(map(str, ids))}", placeholder=placeholder, options=opts))

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await _check(interaction)

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls([int(i) for i in match["ids"].split(",")])

    async def callback(self, interaction: discord.Interaction):
        task = service(interaction).store.get(int(self.item.values[0]))
        if not task:
            return await interaction.response.send_message("That task no longer exists.", ephemeral=True)
        view = discord.ui.View(timeout=None)
        view.add_item(CategorySelect(task.id, f"Move “{short(task.content, 60)}” to…", task.category))
        await interaction.response.send_message(view=view, ephemeral=True)


class DoneSelect(discord.ui.DynamicItem[discord.ui.Select], template=r"(?:tara|kira|charles):done:(?P<ids>[\d,]+)"):
    """Tick off one or more tasks."""

    def __init__(self, tasks: list[Task] | list[int]):
        ids = [t.id if isinstance(t, Task) else t for t in tasks]
        opts = [discord.SelectOption(label=short(t.content), value=str(t.id), emoji=emoji(t.category))
                for t in tasks if isinstance(t, Task)] or [discord.SelectOption(label=str(i), value=str(i)) for i in ids]
        super().__init__(discord.ui.Select(
            custom_id=f"tara:done:{','.join(map(str, ids))}", placeholder="✅ Mark done…",
            min_values=1, max_values=len(opts), options=opts))

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await _check(interaction)

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls([int(i) for i in match["ids"].split(",")])

    async def callback(self, interaction: discord.Interaction):
        svc = service(interaction)
        names = []
        for v in self.item.values:
            t = await svc.complete(int(v))
            if t:
                names.append(f"~~{short(t.content)}~~")
        remaining = svc.store.open_tasks(interaction.user.id)
        await interaction.response.edit_message(
            embed=grouped_embed("Your open tasks", remaining, footer=f"Done: {len(names)}"),
            view=list_view(remaining))


class UndoButton(discord.ui.DynamicItem[discord.ui.Button], template=r"(?:tara|kira|charles):undo:(?P<ids>[\d,]+)"):
    def __init__(self, ids: list[int]):
        super().__init__(discord.ui.Button(
            label="Undo", style=discord.ButtonStyle.secondary, emoji="↩️",
            custom_id=f"tara:undo:{','.join(map(str, ids))}"))
        self.ids = ids

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return await _check(interaction)

    @classmethod
    async def from_custom_id(cls, interaction, item, match, /):
        return cls([int(i) for i in match["ids"].split(",")])

    async def callback(self, interaction: discord.Interaction):
        svc = service(interaction)
        for i in self.ids:
            await svc.delete(i)
        await interaction.response.edit_message(content="Undone, those tasks were removed.", embed=None, view=None)


def _fits(ids: list[int], prefix: str) -> list[int]:
    # custom_id is capped at 100 characters; keep as many ids as fit.
    out: list[int] = []
    for i in ids:
        if len(prefix) + len(",".join(map(str, out + [i]))) > 100:
            break
        out.append(i)
    return out


def added_view(added: list[Added]) -> discord.ui.View | None:
    """Only tasks that landed in Inbox get a menu; everything else is just the one-line reply."""
    inbox = [a.task for a in added if a.task.category == INBOX]
    if not inbox:
        return None
    view = discord.ui.View(timeout=None)
    for t in inbox[:5]:
        view.add_item(CategorySelect(t.id, f"Where does “{short(t.content, 60)}” go?"))
    return view


def list_view(tasks: list[Task]) -> discord.ui.View | None:
    if not tasks:
        return None
    view = discord.ui.View(timeout=None)
    keep = set(_fits([t.id for t in tasks[:25]], "tara:done:"))
    view.add_item(DoneSelect([t for t in tasks if t.id in keep]))
    keep = set(_fits([t.id for t in tasks[:25]], "tara:fix:"))
    view.add_item(FixPicker([t for t in tasks if t.id in keep], "Move a task to another category"))
    return view


def added_summary(added: list[Added]) -> str:
    lines = []
    for a in added:
        t = a.task
        line = f"Added **{short(t.content, 200)}** to {emoji(t.category)} **{t.category}**"
        if t.due_date:
            line += f" · Date: {t.due_date}"
        else:
            from .dates import date_mentions
            if date_mentions(t.content):
                line += " · Date unclear; supply one valid date."
        if t.category == INBOX:
            line += " (pick a category below)"
        lines.append(line)
    return "\n".join(lines)[:2000]


async def send_added(send, added: list[Added], **kwargs) -> None:
    view = added_view(added)
    if view:
        kwargs["view"] = view
    await send(added_summary(added), **kwargs)


class AddModal(discord.ui.Modal, title="Add tasks"):
    text = discord.ui.TextInput(
        label="One task per line", style=discord.TextStyle.paragraph, max_length=4000,
        placeholder="plan for stack marketing meeting\ncs 373 hw 3\napply to jane street")

    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer(thinking=True)
        added = await service(interaction).add_from_text(interaction.user.id, self.text.value)
        if not added:
            return await interaction.followup.send("I couldn't find any tasks in that.")
        await send_added(interaction.followup.send, added)


# ---- the bot -------------------------------------------------------------------

def control_command(content: str, trigger: str) -> str | None:
    """"t listen" starts listening mode, "t end" stops it."""
    if not trigger:
        return None
    m = re.fullmatch(rf"\s*{re.escape(trigger)}\s*[:,]?\s*(listen|end|stop)\s*", content, re.IGNORECASE)
    if not m:
        return None
    return "listen" if m.group(1).lower() == "listen" else "end"



def task_text(content: str, bot_id: int, trigger: str, always: bool = False) -> str | None:
    """Return the task text if this message is meant for Tara, else None.

    A message is for Tara if it starts with the trigger word ("t do cs 373 hw",
    "t: ...", "T, ..."), mentions the bot, or (with always=True) is in a DM or
    the tasks channel.
    """
    mention = re.compile(rf"<@!?{bot_id}>")
    mentioned = bool(mention.search(content))
    text = mention.sub("", content).strip()
    m = re.match(rf"^{re.escape(trigger)}(?:\s*[:,]\s*|\s+)(.+)", text, re.IGNORECASE | re.DOTALL) if trigger else None
    if m:
        return m.group(1).strip() or None
    if mentioned or always:
        return text or None
    return None


class Tara(commands.Bot):
    def __init__(self, svc: TaskService, task_channel_id: int | None, allowed: set[int], guild_id: int | None,
                 trigger: str = "t"):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(command_prefix=commands.when_mentioned, intents=intents)
        self.service = svc
        self.task_channel_id = task_channel_id
        self.allowed = allowed
        self.guild_id = guild_id
        self.trigger = trigger
        self.listening: set[tuple[int, int]] = set()  # (user id, channel id) in "t listen" mode
        self.tree.interaction_check = self._allowed_interaction  # type: ignore[method-assign]

    def is_allowed(self, user: discord.abc.User) -> bool:
        return not self.allowed or user.id in self.allowed

    async def _allowed_interaction(self, interaction: discord.Interaction) -> bool:
        if self.is_allowed(interaction.user):
            return True
        await interaction.response.send_message("Sorry, this is a private todo bot.", ephemeral=True)
        return False

    async def setup_hook(self):
        self.add_dynamic_items(CategorySelect, FixPicker, DoneSelect, UndoButton)
        register_commands(self.tree)
        if self.guild_id:
            guild = discord.Object(id=self.guild_id)
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)
        else:
            await self.tree.sync()

    async def on_ready(self):
        log.info("Logged in as %s", self.user)
        if self.user and self.user.name != "Tara":
            try:
                await self.user.edit(username="Tara")
            except discord.HTTPException:
                log.exception("Could not rename the Discord bot to Tara")
        channel = self.get_channel(self.service.siri_channel_id)
        guild = getattr(channel, "guild", None)
        if guild and guild.me and guild.me.nick and guild.me.nick.casefold() in {"charles", "kira"}:
            try:
                await guild.me.edit(nick="Tara")
            except discord.HTTPException:
                log.exception("Could not update the old server nickname")

    async def on_message(self, message: discord.Message):
        if message.author.bot or not self.is_allowed(message.author):
            return
        feedback = re.fullmatch(
            r"\s*(correction|clarification|category|date)(?:\s+#(\d+))?\s*:\s*(.*?)\s*",
            message.content, re.I | re.S)
        reference = getattr(message, "reference", None)
        kwargs = {"mention_author": False, "allowed_mentions": discord.AllowedMentions.none()}
        if reference and reference.message_id and reference.channel_id == message.channel.id:
            capture_id = None
            try:
                original = reference.resolved
                if not isinstance(original, discord.Message):
                    original = await message.channel.fetch_message(reference.message_id)
                if self.user and original.author.id == self.user.id:
                    capture_id = self.service.store.message_capture(message.channel.id, original.id)
                    if not capture_id:
                        # Preserve replies to older messages that still display their ID.
                        legacy = re.search(r"Capture: `(?:resolved:)?([0-9a-f]{32})`", original.content)
                        capture_id = legacy.group(1) if legacy else None
                if capture_id:
                    kind = feedback.group(1).lower() if feedback else (
                        "details" if message.content.strip().casefold() == "details" else "reply")
                    text = feedback.group(3).strip() if feedback else message.content.strip()
                    task_id = int(feedback.group(2)) if feedback and feedback.group(2) else None
                    if len(text) >= 2 and (text[0], text[-1]) in {
                        ('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")
                    }:
                        text = text[1:-1].strip()
                    response = await self.service.capture_feedback(
                        message.author.id, capture_id, kind, text, task_id)
                    sent = await message.reply(response[:1800], **kwargs)
                    self.service.store.link_siri_message(message.channel.id, sent.id, capture_id)
                    return
            except ValueError as exc:
                sent = await message.reply(str(exc)[:1800], **kwargs)
                if capture_id:
                    self.service.store.link_siri_message(message.channel.id, sent.id, capture_id)
                return
            except discord.HTTPException:
                await message.reply("I couldn't read or reply to the original message. Please try again.", **kwargs)
                return
        if feedback:
            await message.reply("Reply to my Siri log message with that feedback so I know which capture you mean.", **kwargs)
            return
        key = (message.author.id, message.channel.id)
        cmd = control_command(message.content, self.trigger)
        if cmd == "listen":
            self.listening.add(key)
            await message.add_reaction("👂")
            return await message.reply(
                f"Listening. Every message you send here is a task until you say `{self.trigger} end`.",
                mention_author=False)
        if cmd == "end":
            if key in self.listening:
                self.listening.discard(key)
                await message.add_reaction("👍")
                await message.reply("Stopped listening.", mention_author=False)
            return

        in_dm = isinstance(message.channel, discord.DMChannel)
        in_task_channel = bool(self.task_channel_id and message.channel.id == self.task_channel_id)
        always = in_dm or in_task_channel or key in self.listening
        text = task_text(message.content, self.user.id, self.trigger, always=always)
        # Bare completion statements retain their existing any-channel behavior.
        if not text and completion_text(message.content):
            text = message.content
        if not text:
            return
        result = await self.service.handle_text(message.author.id, text)
        if result.action in {"empty", "cancelled"}:
            return
        if result.tasks:
            await message.add_reaction("✅" if result.action == "completed" else "👍")
        summary = result.message
        if result.action == "added":
            summary = added_summary(result.added)
        elif result.action == "completed":
            summary = "\n".join(f"Marked **{short(t.content)}** complete." for t in result.tasks)
        kwargs = {"mention_author": False, "allowed_mentions": discord.AllowedMentions.none()}
        view = added_view(result.added)
        if view:
            kwargs["view"] = view
        await message.reply(summary[:2000], **kwargs)


def register_commands(tree: app_commands.CommandTree):
    @tree.command(name="teach", description="Teach a recurring Siri mishearing; optionally limit its context")
    @app_commands.autocomplete(category=category_autocomplete)
    async def teach(interaction: discord.Interaction, original: str, intended: str,
                    category: str | None = None, context: str = ""):
        try:
            memory_id = service(interaction).store.teach_speech(
                interaction.user.id, original, intended, checked_category(category) if category else None,
                context, "pattern" if context else "vocabulary")
        except ValueError as exc:
            return await interaction.response.send_message(str(exc), ephemeral=True)
        await interaction.response.send_message(
            f"Learned correction #{memory_id}: {short(original)} → {short(intended)}. "
            "Use /forget-memory to disable it.", ephemeral=True, allowed_mentions=discord.AllowedMentions.none())

    @tree.command(name="speech-memory", description="Show your active vocabulary and confirmed speech examples")
    async def speech_memory(interaction: discord.Interaction):
        rows = service(interaction).store.speech_memories(interaction.user.id)
        message = "\n".join(f"#{r['id']} [{r['kind']}, {r['category'] or 'global'}] "
                            f"{short(r['original'], 40)} → {short(r['intended'], 40)}"
                            for r in rows[:15])
        await interaction.response.send_message(message or "No speech memories yet.", ephemeral=True,
                                                 allowed_mentions=discord.AllowedMentions.none())

    @tree.command(name="forget-memory", description="Disable one of your learned speech rules or examples")
    async def forget_memory(interaction: discord.Interaction, memory_id: int):
        changed = service(interaction).store.disable_speech_memory(interaction.user.id, memory_id)
        await interaction.response.send_message("Memory disabled." if changed else "Active memory not found.", ephemeral=True)

    @tree.command(name="captures", description="Inspect your recent raw and corrected phone captures")
    async def captures(interaction: discord.Interaction):
        rows = service(interaction).store.db.execute("""SELECT * FROM speech_captures
            WHERE user_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 5""", (interaction.user.id,)).fetchall()
        message = "\n\n".join(f"[{r['status']}]\n"
                              f"Heard: {short(r['raw'], 100)}\nUsed: {short(r['accepted'] or '', 100)}\n"
                              f"Task IDs: {r['task_ids']}" for r in rows)
        await interaction.response.send_message(message[:1900] or "No phone captures yet.", ephemeral=True,
                                                 allowed_mentions=discord.AllowedMentions.none())

    @tree.command(name="add", description="Add tasks; I'll sort them into categories")
    @app_commands.describe(text="Optional. Leave empty to open a box for several lines.")
    async def add(interaction: discord.Interaction, text: str | None = None):
        if not text:
            return await interaction.response.send_modal(AddModal())
        await interaction.response.defer(thinking=True)
        added = await service(interaction).add_from_text(interaction.user.id, text)
        if not added:
            return await interaction.followup.send("I couldn't find any tasks in that.")
        await send_added(interaction.followup.send, added)

    @tree.command(name="list", description="Show your open tasks, tick them off or move them")
    @app_commands.autocomplete(category=category_autocomplete)
    async def list_(interaction: discord.Interaction, category: str | None = None):
        try:
            name = checked_category(category) if category else None
        except ValueError as exc:
            return await interaction.response.send_message(str(exc), ephemeral=True)
        tasks = service(interaction).store.open_tasks(interaction.user.id, name)
        footer = f"Showing the first 25 of {len(tasks)}" if len(tasks) > 25 else None
        view = list_view(tasks)
        kwargs = {"view": view} if view else {}
        await interaction.response.send_message(
            embed=grouped_embed("Your open tasks", tasks, footer), ephemeral=True, **kwargs)

    @tree.command(name="keyword", description="Teach me a word that always means a category")
    @app_commands.describe(word="e.g. 'regression' for STAT 417, or 'figma' for Stack")
    @app_commands.autocomplete(category=category_autocomplete)
    async def keyword(interaction: discord.Interaction, category: str, word: str):
        try:
            category = checked_category(category)
        except ValueError as exc:
            return await interaction.response.send_message(str(exc), ephemeral=True)
        service(interaction).teach_keyword(category, word.strip())
        await interaction.response.send_message(
            f"Got it. Tasks mentioning **{word.strip()}** now go to {emoji(category)} **{category}**.",
            ephemeral=True)

    @tree.command(name="categories", description="See the categories and the words I use to recognise them")
    async def categories(interaction: discord.Interaction):
        learned = service(interaction).store.keywords()
        embed = discord.Embed(title="Categories", color=discord.Color.blurple(),
                              description="Tag a task to force a category: `stack: ...`, `#mlp ...`, `[cs 211] ...`")
        await interaction.response.defer(ephemeral=True)
        for c in CATEGORIES:
            if len(embed.fields) == 25:
                await interaction.followup.send(embed=embed, ephemeral=True)
                embed = discord.Embed(title="Categories (continued)", color=discord.Color.blurple())
            words = list(c.keywords) + learned.get(c.name, [])
            value = "Matched by name or course number."
            if words:
                value += "\nAlso: " + ", ".join(words[:40])
            embed.add_field(name=f"{emoji(c.name)} {c.name}", value=value[:150], inline=False)
        await interaction.followup.send(embed=embed, ephemeral=True)


def env_int(name: str) -> int | None:
    v = os.getenv(name, "").strip()
    return int(v) if v else None


def env_ids(name: str) -> set[int]:
    return {int(x) for x in os.getenv(name, "").replace(" ", "").split(",") if x}
