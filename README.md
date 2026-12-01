# Tara

Siri captures and replies are automatically posted as **Keshav:** / **Tara:**
exchanges in Discord channel `1559954374007070790`. Delivery retries independently
of task capture. Set `SIRI_CHANNEL_ID=0` to disable, or override it to change the channel.
The bot needs View Channel and Send Messages there.

A Discord bot that turns whatever you type into sorted tasks on a Notion board.

Type `plan for stack marketing meeting` and it lands in the **Stack** column as
"Plan for stack marketing meeting". Paste a whole brain-dump, one task per line,
and every line gets sorted. No LLM: categories come from rules plus a small
classifier that learns from your corrections.

## How it sorts

1. **Tags win.** `stack: send update`, `#mlp write results`, `[cs 211] lab 4`, or
   `finish homework #stat417` force a category and the tag is removed from the task.
2. **Rules.** Course codes in any form (`cs 373`, `CS373`, `cs-37300`, a bare `373`),
   category names (`stack`, `mlp`), and recruiting words (interview, leetcode,
   resume, internship, apply, coffee chat, referral, OA…).
3. **Classifier.** A TF-IDF + logistic regression model (scikit-learn) trained on
   seed examples and every correction you make. It's only trusted when confident.
4. **Inbox.** Anything still unclear goes to an **Inbox** column, and the bot shows a
   menu asking where it belongs. Your answer moves it in Notion and trains the model.

You can also teach it permanent words with `/keyword` (e.g. `regression` → STAT 417).
Categories, colors and rules live in `tara/categories.py`.

## In Discord

| What | How |
| --- | --- |
| Add tasks | Start a message with `t` in any channel (`t do cs 373 hw`), type in your tasks channel, DM Tara, or @mention it. Or `/add` (opens a box for several lines). |
| Add a bunch | `t listen`, then every message you send in that channel is a task until `t end`. |
| Fix a category | `/list` → "Move a task to another category". Inbox tasks get a menu right in the reply. |
| See / finish tasks | `/list` (optionally one category), then "Mark done". |
| Mark a task done in chat | Say `write the report is done`, `write the report finished`, or `finished write the report`. Small typos and reordered words can match an open task; close candidates need clarification. |
| Teach a word | `/keyword category word` |
| See the rules | `/categories` |

Completion searches only your own open tasks. Exact matches take precedence;
otherwise Tara compares letter similarity and word order using
[RapidFuzz](https://rapidfuzz.github.io/RapidFuzz/Usage/fuzz.html). A fuzzy match
needs at least 88/100 similarity and an 8-point lead over the next candidate.
For example, `urban video interview is done` can match `Do urbn video interview`.
Numbers must match, so `homework 2` cannot complete `homework 3`, and leaving out
an assignment number requires clarification by supplying it. Close matches return
candidate names; weak matches return "not found". Neither creates a new task.
`complete X` still adds a task; `X is complete` completes one.

To dismiss voice capture, say `nothing`, `never mind`, `no`, `bye`, `goodbye`,
`cancel that`, or `scratch that`. Whole cancellation phrases accept punctuation,
polite wording, and combinations such as `No, never mind, thanks`. They create
no tasks and make no Notion changes. The phone gets a short `Cancelled.` response;
Discord stays silent. Longer task titles such as `say goodbye to the team` still
work normally.

## Setup

### 1. Discord bot
In the [Developer Portal](https://discord.com/developers/applications) → your app → **Bot**:
- Turn on **Message Content Intent** (needed to read your messages).
- **Reset Token** and keep it for `DISCORD_TOKEN`.

If the bot isn't in your server yet: **OAuth2 → URL Generator**, scopes `bot` and
`applications.commands`, permissions *Send Messages*, *Read Message History*,
*Embed Links*, then open the URL.

Optional, in Discord with Developer Mode on (Settings → Advanced): right-click your
tasks channel → *Copy Channel ID* for `TASK_CHANNEL_ID`, your server icon → *Copy
Server ID* for `GUILD_ID`, and your own name → *Copy User ID* for `ALLOWED_USER_IDS`.

### 2. Notion board
1. At [notion.so/my-integrations](https://www.notion.so/my-integrations), copy your
   integration's secret for `NOTION_TOKEN`.
2. Make an empty Notion page, then **⋯ → Connections → add your integration**.
3. Run, with the page's link:
   ```bash
   pip install -r requirements.txt
   cp .env.example .env        # put NOTION_TOKEN in it
   python -m scripts.setup_notion "https://www.notion.so/Your-Page-abc123..."
   ```
   It prints `NOTION_DATABASE_ID=...`. Put that in `.env`.
4. In Notion, on the new **Tasks** table: **⋯ → Layout → Board**, group by
   **Category**. Each category is now a colored column. To hide finished tasks,
   add a filter **Done is unchecked**. (Notion's API can't set the layout, so this
   one click is manual.)

### 3. Run locally
```bash
python -m tara
```

## Keep it online 24/7 (Railway)

1. Sign in at [railway.com](https://railway.com) with GitHub → **New Project →
   Deploy from GitHub repo** → `productivitybot`.
2. **Variables**: add `DISCORD_TOKEN`, `NOTION_TOKEN`, `NOTION_DATABASE_ID`, and any
   optional ones from `.env.example`. Set `DATA_DIR=/data`.
3. **Add a Volume** to the service, mount path `/data` (so learned keywords and
   corrections survive redeploys).
4. Deploy. `railway.json` starts `python -m tara`, checks `/health`, and restarts
   it if it crashes. Discord works without a public domain; phone capture needs
   a public HTTPS domain pointing to the HTTP server's port.

Alternatives: a free-tier Oracle Cloud VM or any always-on box with
`python -m tara` under systemd; Fly.io also works with a volume.

## Phone capture: Siri and the Lock Screen

For the Railway-to-Lightsail migration, see the
[Lightsail setup and cutover guide](deploy/lightsail/README.md). It includes the
systemd service, credential rotation, database transfer, and HTTPS requirements.

New options added to the existing Notion **Category** select property are imported
automatically at startup and about once per minute while Tara runs. Names and
colors are cached persistently. New categories work with explicit tags, trailing
phrases (`follow up for Research`), category replies, autocomplete, and learning
from category corrections. Use a category name of at most 50 characters. This
imports additions; deleting/renaming a category does not migrate existing tasks.
With more than 25 categories, use command autocomplete or `category: name` replies
to reach options outside the quick menu.

Task dates are recognized from wording such as "Go to the event on October 20",
"submit homework tomorrow", "on Friday", "next Monday", "in 3 days", or an
ISO date (`2026-10-20`). Recognized date phrases and their connectors (such as
"due October 20") are removed from the title and stored in a separate `due_date`;
Notion sync automatically creates and fills a **Date** property. Raw capture
wording is preserved in the transcript. Unclear dates stay in the title.
Trailing category phrases are also separated: "Follow up with guy making merch
for Stack" becomes "Follow up with guy making merch" in **Stack**. This works
with configured category names (including `CS211` for `CS 211`) after `for`, `in`,
or `under`, and with existing explicit category tags. Category words elsewhere in
a title are preserved. Dates and category phrases can be used together.
Relative dates use `TASK_TIMEZONE` (default `America/Indiana/Indianapolis`).
Month/day dates without a year use their next occurrence; numeric dates use US
month/day order (`10/20/2026`). "Next Friday" means the next Friday strictly after
today. Invalid, conflicting, or unsupported date ranges stay unset. This version
captures calendar dates, not times or reminders. Existing tasks are not backfilled.
Reply to a Siri log message with `date: October 20` to set a date, `date: none` to
clear it, or `date #123: October 20` to choose one task from a multi-task capture.

Personal Siri post-processing supports learned vocabulary, contextual phrases,
phonetic retrieval, category history, and optional Groq correction. See the
[speech correction guide](docs/speech-correction.md) for configuration and the
reply-based corrections, clarifications, category feedback, and capture details.
Standalone `/teach`, `/captures`, and `/forget-memory` commands manage rules and history.

Tara also runs an authenticated `POST /capture` endpoint alongside Discord.
Both entrances call the same Python task handler; the phone sends dictated text,
and Discord calls the handler directly. Completion statements work through both.

Set `CAPTURE_TOKEN` and `CAPTURE_USER_ID` in Railway and generate a public HTTPS
domain. Until both variables are configured, phone capture is disabled and
Discord continues working. Keep one replica and the `/data` volume for durable
tasks, capture request IDs, and the Notion sync queue. `GET /health` is the
deployment healthcheck.

See [the phone capture setup guide](docs/phone-capture.md) for the exact variables,
API contract, and one Shortcut named Tara that can be launched through Siri
or a Lock Screen control. The Shortcut requires setup and permissions on your
iPhone; this repository does not install it remotely.

Notion updates retry on local changes and every 30 seconds. Tara adds a
`Charles ID` property to the board to recover pages after a lost creation response.
Captures are saved locally before the API responds; its response distinguishes
pending sync from a task already synced to Notion.

## Development
```bash
pip install -r requirements-dev.txt
pytest
```
Tests cover the parser, classifier, a fake Notion API, and the Discord components.

## Limits of this version
- Ticking **Done** in Notion doesn't sync back to Discord's `/list` (Discord → Notion only).
- Only the first 25 tasks show in a menu (Discord's limit); `/list category` narrows it.

## Outlook inbox summaries (hosted, opt-in)

The v0.4.2 extension captures sender, subject, displayed time and preview from
rendered main Inbox rows. A dedicated authenticated API on Tara durably queues
these summaries for a separate Notion email database. One-time pairing survives
browser restarts; offline uploads and Notion delivery retry automatically. No
Terminal or localhost helper is required for daily use.

The hosted version is deployed on Lightsail and live delivery has been verified.
Existing queued snapshots are preserved through destination preparation. First
seen records service receipt time; Outlook's displayed time remains separate.

Coverage is partial: full bodies and unloaded messages are excluded. Deduplication
uses summary fingerprints rather than verified message IDs; identical summaries
may merge and changed summaries may appear again.

See [hosted setup, approval boundaries, and recovery](docs/outlook-hosted-sync.md).

## Assignment imports and due-today routing

The optional [Gradescope importer](docs/gradescope-import.md) polls configured
courses and adds assignments with due dates to the existing task board. It
deduplicates by course and assignment ID, preserves user edits, and defers entries
with missing deadlines. Private session configuration is required.

[Due-today routing](docs/today-routing.md) automatically moves unfinished tasks
due today into the Today category using code and the configured task timezone.

## Informational task tags

Enabled November 30, 2026 on Lightsail’s `tara-worker` in `us-east-2`. The deployed worker verified the task board schema, passed a live Luna check with synthetic input, and completed its first live board scan. The public capture health check passed after restart.

Tara fills two informational selects on each eligible task. The classifier writes both together, and task capture returns independently.

| Score | Capability | Risk |
| --- | --- | --- |
| 1 | 1 - Autonomous | 1 - Low Risk |
| 2 | 2 - Human-Assisted Autonomous | 2 - Medium Risk |
| 3 | 3 - Agent-Assisted Manual | 3 - High Risk |
| 4 | 4 - Physical | |

In webhook mode the worker handles page creations and property edits on the task board. It checks Task, Category and Done, skips blank or completed cards, and preserves existing ratings and subsequent manual edits. On activation the worker can add missing **Capability** and **Risk** selects. New rating values become available as they are used. [Notion select properties](https://developers.notion.com/reference/page-property-values#select)

For each eligible task, the worker prepares 70 historical samples, retrieves 12 labeled examples per sample, blends logistic regression and Luna votes equally, and stops once both nested modes are fixed. A tie selects the higher rating. The benchmark’s homework rule assigns capability 3 and risk 3 locally. The fingerprint and received votes are saved in `DATA_DIR/task-ratings.sqlite3`. This keeps the plan stable on retry and lets a failed Notion update reuse the completed rating. The worker rechecks title, category, board membership and controls before each new Luna call and before publishing. A simultaneous Notion edit can still race the final update. [Classifier evaluation](docs/classifier-inference-cost-2026-11-29.md)

To prepare the private history locally, run the following from the project directory.

```sh
.venv/bin/python -m scripts.prepare_task_rating_history data/labeling/tara-interaction-risk-proposed.csv data/labeling/runtime/task-rating-history.csv
```

For an approved rollout, provision this owner-readable CSV as `/var/lib/tara/task-rating-history.csv` on the existing Lightsail worker. Set `TARA_RATING_HISTORY` to that path and provision `OPENAI_API_KEY` through the service’s private secret configuration. Then restart Tara with its existing task-board Notion connection. The CSV contains IDs, titles, board categories, and interaction/risk labels. Each Decisions request sends the eligible task’s title and board category plus 12 labeled historical titles and categories. Confirm the historical examples are approved for ongoing use before enabling classification. Keep the CSV and credentials outside source control. The Luna worker takes precedence over the earlier `AUTOMATION_ASSESSMENT_CONFIG` classifier when both are configured.
