# Human task labeling

Use http://127.0.0.1:8768/ in ChatGPT's in-app browser. Do not use the old standalone
HTML preview. The local service saves every factor answer atomically to
`data/labeling/tara-factor-labels.json` before acknowledging it. That file is
readable directly by the assistant, private (0600), and excluded from Git.
No user-managed Terminal, picker, export, model call, or Notion write is required.

The minimal UI shows title, category, completed count and three numbered factor
rows. Keys 1–4 answer the highlighted row. Capability measures ability regardless
of quality; context measures sufficiency for quality; risk is Low/Medium/High/Private.
Private labels carry an explicit provider-exclusion flag.

A save failure never advances silently. The UI re-reads disk state after uncertain
outcomes; if the service cannot be reached, labeling is disabled. Restarting the
service reads the saved file. Reopening the page resumes from disk, independent of
browser storage. Concurrent stale-tab writes are rejected rather than overwriting
other answers. The agent manages this loopback service; after Mac restart it may
need starting again, but the labels remain on disk.

Service command (agent setup):
`.venv/bin/python -m scripts.task_labeler_server --html data/labeling/Label-your-tasks.html --labels data/labeling/tara-factor-labels.json --port 8768`

Source and snapshot building remain in ui/task-labeler and scripts/build_task_labeler.py.
Only synthetic fixtures are used by tests/test_task_labeler_server.py and
tests/test_task_labeler.cjs. The service checks host, origin, per-process UI token,
request size, task IDs, factor choices and revision. It serves only the labeler
and its state, not arbitrary files. No external network calls are made.

Press H for a homework task. Its override is Homework and all three factors are null.

Never use standalone HTML files or embedded HTML previews to collect user input or save work. Use a native interface or a service that saves each accepted change to durable storage.

Before asking anyone to label a dataset, verify a synthetic answer survives a service
restart and can be read independently from disk. The first labeler stored answers in
viewer storage and tested only simulated recovery. Its completion counter could
therefore reach 88 even though Tara had no retrievable record.
