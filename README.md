# Tara

Tara captures tasks throughout the day and keeps them organized on a Notion board. An AWS Lightsail worker handles capture, imports, and classification.

## Access

| Where | How to use Tara |
| --- | --- |
| Siri on iPhone | Say “Siri, Tara,” then dictate a task. The Shortcut sends the text and returns a confirmation. [Shortcut setup](docs/phone-capture.md#2-build-one-shortcut-named-tara) |
| Discord bot | DM Tara, use `/add`, or type `t` followed by a task in a server channel. Use `/list` to move or finish tasks. |
| Mac hotkey | Press **Control–Shift–Space** from any app, type a task, and press **Return** to submit. Press the same hotkey again to switch to [Google Calendar capture](docs/hotkey-calendar.md). [Mac app](macos/TaraCapture) |

## Task board

For example, `cs 373: submit lab tomorrow` creates **Submit lab** in **CS 373** with tomorrow’s date. Without an explicit category, Tara uses keywords and a classifier that learns from corrections. Uncertain tasks land in **Inbox**. When an unfinished task is due today, Tara moves it to **Today**. [Due-date routing](docs/today-routing.md)

## Automatic imports

- **Gradescope** adds assignments from configured courses to the task board with their deadlines. Tara defers assignments that lack a due date and uses assignment IDs to prevent duplicates. [Gradescope setup](docs/gradescope-import.md)
- **Outlook** mirrors the sender, subject, displayed time, and preview from visible main Inbox rows into a separate Notion email database. After pairing, capture runs while the inbox is open. [Outlook setup](docs/outlook-hosted-sync.md)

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

To run the worker, configure `DISCORD_TOKEN` in a local `.env` and run `python -m tara`. Set `NOTION_TOKEN` and `NOTION_DATABASE_ID` to sync to a development board. [Environment settings](.env.example) · [Lightsail operations](deploy/lightsail/README.md)

## Instagram Reels

Share a public Reel through Siri, Discord, or the Mac hotkey. Tara saves the link and your optional note on the card. A paired ChatGPT Work cloud chat receives the complete MP4 with sound and can return a title for that same card using your ChatGPT subscription. An audiovisual connection test must pass before real clips are released. [Set up Tara Reels](docs/reel-work.md)
