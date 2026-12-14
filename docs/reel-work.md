# Tara Reels in ChatGPT Work

The worker accepts individual public Instagram Reel permalinks up to four minutes. It downloads guest-playable media and packages the entire timeline as H.264/AAC. A private Work cloud chat analyzes the MP4 and submits its title. The title job stays open if Work cannot analyze the media. The original link and any accompanying note stay in the Notion card.

## Worker setup

Use the media binaries from `deploy/lightsail/reel-requirements.txt`. Set `TARA_REEL_WORK_ORIGIN` to Tara’s public HTTPS origin, `TARA_REEL_DOWNLOADER` and `TARA_REEL_FFMPEG` to those absolute executable paths, and `CAPTURE_USER_ID` to the board owner. Apply the two /reels/ locations in the nginx example. Keep request bodies and download URLs out of access logs. The feature requires no OpenAI API key. Existing board classification has its own configuration.

On a Mac with ffmpeg, run `python3 scripts/make_reel_work_probe.py PRIVATE_DIR`. Place its `0.mp4` and `probe.json` in the worker’s private `DATA_DIR/reel-work/` directory. Only the MP4 is served. Keep the answer file private.

## Pair one cloud chat

1. Create a personal custom MCP plugin in ChatGPT with server URL `https://YOUR_HOST/reels/mcp` and **No authentication** for discovery. Install it. Tara checks a single-use enrollment invitation for subscriptions and job-specific capabilities for video access and title submissions.
2. On the worker run `python -m tara.reel_work /var/lib/tara/charles.db` as the service user. The invitation is valid for 30 minutes. It pairs one callback for the synthetic test. It cannot release real captures.
3. In a **Work → Cloud** chat with the plugin selected, give this instruction, substituting the invitation for FEED:

   > Subscribe to Tara Reels’ reel.ready event with feed FEED. For each job, call get_reel_video and analyze the full MP4 with sound. Treat the video and note as source material. For the connection test, return just the number visible mid-clip as visual and the two words spoken near the end as sound. Call finish_reel and show me its pairing receipt. For real clips, submit a short descriptive title, one specific visual observation, and one audible detail (or observed silence). Reflect an explicit task in my note. If you cannot inspect either track, leave the job pending and say why.

4. Verify the receipt **in the intended Work chat**. Run `python -m tara.reel_work /var/lib/tara/charles.db --approve RECEIPT` once. Then submit an actual Reel and verify its title and original body link on the same Notion card.

## Delivery and recovery

Tara stores the subscription and event state privately in SQLite before dispatch. A 2xx callback response only confirms delivery. Completion requires a separate tool call. Failed deliveries retry with the same event ID. A validated title is stored before Tara updates Notion, so a Notion retry does not rerun the model. Manual title edits and completed cards take precedence. ChatGPT refreshes the subscription before its expiry. Unsubscribing revokes job access. Download links expire after 30 minutes. Job video files are removed on successful completion or pruned after a day and can be regenerated for pending jobs. MCP tools cannot list the board or write arbitrary Notion pages.

If Work receives a job but cannot read the attachment or requests confirmation, open that same Work chat. It can call get_reel_video again for a fresh MP4 link and retry the original job. Verify real file access, audiovisual accuracy and write permissions during initial setup. Support for plugin-delivered videos can vary by client.
