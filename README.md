# Tara

Tara turns quick captures into categorized tasks on a Notion board. Press **Control–Shift–Space** on macOS, dictate to Siri, or type `t cs 373: submit lab tomorrow` in Discord. The Lightsail worker saves the task, assigns its category, and syncs its due date to Notion.

Gradescope assignments with deadlines go to the same board. Unfinished tasks due today move to **Today**. The Outlook extension mirrors visible inbox rows to a separate email database. [Gradescope](docs/gradescope-import.md) · [Today routing](docs/today-routing.md) · [Outlook](docs/outlook-hosted-sync.md)

## Task classification

A signed Notion webhook tells Tara when a card is created or edited. After edits settle, Tara reads the current card. **Capability** measures how much human involvement completion requires. **Risk** measures the consequences of getting it wrong. Both tags are informational.

```mermaid
flowchart TD
    A["Notion webhook: Which card changed?"] --> B{"Eligibility: Active, titled, and both tags empty?"}
    B -->|No| STOP([Do not classify])
    B -->|Yes| R{"Title rules: Task or non-task signal?"}
    R -->|Non-task only| STOP
    R -->|Task only| H
    R -->|Both or neither| S{"LogReg spam filter: Random typing?"}
    S -->|Yes| STOP
    S -->|No| D{"DeBERTa-v3-large: Task or non-task?"}
    D -->|Non-task| STOP
    D -->|Task| H{"Homework rule: Does the fixed 3/3 rating apply?"}
    H -->|Yes| RATE([Classify · write Risk and Capability])
    H -->|No| E["7×10 LogReg + Luna: What Risk and Capability ratings fit?"]
    E --> V["Two-stage vote: Which ratings win?"]
    V --> RATE
```

Task detection runs on Lightsail. For ratings, Luna sees the title, board category, and 12 labeled examples per request. Voting stops when neither tag can change. [Classifier benchmark](docs/classifier-inference-cost-2026-11-29.md) · [Spam filter evaluation](docs/task-gate-noise-study.md)

## Development

Use Python 3.12. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
```

To run the worker, configure `DISCORD_TOKEN` in a local `.env` and run `python -m tara`. Set `NOTION_TOKEN` and `NOTION_DATABASE_ID` to sync to a development board. [Environment settings](.env.example) · [macOS capture](macos/TaraCapture) · [Siri setup](docs/phone-capture.md) · [Lightsail operations](deploy/lightsail/README.md)
