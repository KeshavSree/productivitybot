# Move Tara from Railway to Lightsail

Prepared configuration only: no AWS instance, credential rotation, database
transfer, or production cutover has been performed by these files.

## Target

- Ubuntu 24.04 LTS virtual server, preferably 2 GB RAM for Python/scikit-learn.
- Worker: `/opt/tara/app`, virtual environment: `/opt/tara/venv`.
- Persistent database: `/var/lib/tara/charles.db`.
- Credentials: `/etc/tara/tara.env`, owned by root, mode 0600.
- `systemd` restarts the process after failures and starts it on boot.
- The API listens only on localhost; an HTTPS reverse proxy exposes it to Siri.

The Railway-provided hostname does not transfer with the worker. The supplied
Caddy example requires a domain/subdomain. If using an AWS distribution's default
HTTPS hostname instead, finish that design before cutover: allow POST, forward
Authorization, disable caching, and secure the origin connection as well as the
phone-to-distribution connection. A distribution's HTTPS viewer URL alone does
not secure an HTTP connection from the distribution to its origin.

Alternatively, a trusted IP certificate avoids a custom domain and distribution.
Let's Encrypt supports these through Certbot 5.4+ with the `shortlived` profile.
Attach a static IPv4 first. With user approval for the public HTTPS endpoint and
the certificate subscriber agreement, expose TCP 443 and use HTTP 80 for ACME
validation. Use an HTTP-only challenge server initially, then request the
certificate with Certbot's `--webroot`, `--ip-address`, and
`--preferred-profile shortlived` options. Do not use staging certificates for the
phone. Substitute the attached IP into `nginx-ip.conf.template` after issuance.
The renewal service/timer checks twice daily and reloads Nginx after renewal.
Certificates last six days, so automatic renewal is required. HTTP requests to
the capture API are redirected, but the Shortcut must use HTTPS from the start
so its bearer token is never sent over HTTP. Keep port 8080 closed publicly.

References: [IP certificates with Certbot](https://letsencrypt.org/2026/03/11/shorter-certs-certbot),
[attached static IP pricing](https://docs.aws.amazon.com/lightsail/latest/userguide/understanding-static-ip-addresses-in-amazon-lightsail.html).

## Incident response

Replace these credentials at their issuing services, invalidating the old values:

- Discord bot token (`DISCORD_TOKEN`).
- Notion integration secret (`NOTION_TOKEN`), retaining the same integration's
  access to the existing task database if possible.
- Groq API key (`GROQ_API_KEY`).
- Capture bearer token (`CAPTURE_TOKEN`): generate a new random value and replace
  it in the server configuration and Siri Shortcut.
- Any additional credentials actually stored in Railway, including GitHub,
  private registry, or AWS credentials if present. They are not required by Tara.

User IDs, channel IDs, database IDs, category names, and timezone settings are
configuration, not credentials to revoke. Never commit or paste new secrets into
chat. Install replacements on the destination, not into the affected environment.
Review Discord, Notion, Groq and any other affected service activity/usage logs.

## Provision the destination

Create an Ubuntu instance in the chosen AWS region. Attach a static IPv4 address.
Expose HTTPS (443) and HTTP (80, for certificate issuance/redirects) and restrict
SSH (22) to your administrative IP. Do not expose port 8080.

On the new server, before installing any secrets or starting Tara:

```sh
sudo apt-get update
sudo apt-get install -y git python3-venv
sudo useradd --system --home-dir /var/lib/tara --shell /usr/sbin/nologin tara
sudo install -d -m 0755 /opt/tara
sudo git clone https://github.com/KeshavSree/productivitybot.git /opt/tara/app
sudo python3 -m venv /opt/tara/venv
sudo /opt/tara/venv/bin/python -m pip install -r /opt/tara/app/requirements.txt
sudo install -d -m 0700 /etc/tara
sudo install -m 0600 /opt/tara/app/.env.example /etc/tara/tara.env
sudoedit /etc/tara/tara.env
sudo install -d -o tara -g tara -m 0700 /var/lib/tara
sudo install -m 0644 /opt/tara/app/deploy/lightsail/tara.service /etc/systemd/system/tara.service
sudo systemctl daemon-reload
```

These commands are for a fresh server. Use the final approved Git commit when
provisioning. Keep `DISCORD_TOKEN`, `NOTION_DATABASE_ID`, `CAPTURE_USER_ID`, allowed
users, guild/channel IDs, correction mode, and timezone configured appropriately.
The unit fixes DATA_DIR, PORT, and HTTP_HOST; settings from the environment file
cannot redirect this service to an accidental empty database location.

Install Caddy using its official Ubuntu instructions. If using your own hostname,
point its DNS at the static IP and adapt `Caddyfile.example`. Configure the chosen
HTTPS endpoint before updating the phone Shortcut.

## Transfer data and cut over

1. Pause new captures. Freeze the Railway worker before the final copy so that
   only one worker can write tasks. Do not run two production bots concurrently.
2. Obtain the existing `/data/charles.db` through an authorized Railway volume
   or shell export. Use SQLite's backup API to make a consistent standalone file;
   do not copy just the database file from a live writer if journal/WAL data might
   be outstanding. Keep the Railway volume until the migration is confirmed.
3. Transfer that snapshot privately to the new instance, then install it:

   ```sh
   sudo install -o tara -g tara -m 0600 /path/to/transferred/charles.db /var/lib/tara/charles.db
   ```

4. Start the destination only after the snapshot and replacement credentials are
   present: `sudo systemctl enable --now tara`.
5. Confirm the worker connects to Discord and check the new HTTPS `/health` URL.
   Update the Shortcut's `/capture` URL and Authorization bearer token.
6. With user-authorized verification, check a capture, a reply correction, task
   completion, and Notion sync. Preserve task IDs, correction memory, instance ID,
   speech captures, queues and Discord message mappings from the original DB.
7. Retire the Railway service after the cutover is confirmed. Keep a private
   recovery snapshot. Do not resume an obsolete Railway copy after new tasks
   have been written to Lightsail; that would fork the task history.

## Operations

The project Mac has AWS CLI v2 configured with the `tara-deploy` profile for `us-east-2`. To renew its temporary session, run `aws login --profile tara-deploy`. Verify the deployment target with `aws lightsail get-instance --instance-name tara-worker --profile tara-deploy --query 'instance.[name,publicIpAddress,state.name]'`. For releases, use the temporary instance certificate and verify the SSH host keys returned by Lightsail. The worker runs independently of the Mac’s CLI session. [AWS CLI login](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sign-in.html) · [Lightsail instance access](https://docs.aws.amazon.com/cli/latest/reference/lightsail/get-instance-access-details.html)

- Logs: `sudo journalctl -u tara -n 100 --no-pager`.
- Restart: `sudo systemctl restart tara`.
- Update code: fetch the intended commit, install dependencies, then restart;
  preserve `/etc/tara` and `/var/lib/tara`. Never delete the DB during deployment.
- GitHub auto-deploy is not configured by these files. The old Railway deploy
  integration must not be treated as a Lightsail deployment mechanism.
- Plan an off-instance backup/snapshot schedule. The instance disk survives
  process restarts and code updates, but deleting the instance can remove it.
- Archived Notion pages are left archived. A task sync rejected specifically
  because the page is archived is recorded as blocked, preserving its queued
  revision without issuing the same request every 30 seconds. A new local task
  edit clears the block and retries; the API reports `sync_status: blocked` while
  the block remains. No task title or completion state is changed by blocking.

References: [AWS static IP setup](https://docs.aws.amazon.com/lightsail/latest/userguide/lightsail-create-static-ip.html),
[AWS HTTPS options](https://docs.aws.amazon.com/lightsail/latest/userguide/understanding-tls-ssl-certificates-in-lightsail-https.html),
[Caddy installation](https://caddyserver.com/docs/install#debian-ubuntu-raspbian).

## Task gate for Capability and Risk

The rating worker classifies each eligible title before homework handling, ensemble
planning or a saved rating write. A sole positive or negative rule decides locally.
When both rules match or neither does, the worker checks for random typing with
the bundled character model in `tara/task_gate_noise.json.gz`. Titles that pass
that filter go to the short-lived DeBERTa CPU subprocess on Lightsail. The child reads JSON on stdin and returns a binary result.
It does not need network access or provider credentials. A failure defers the job.
The SQLite rating ledger records the decision for that input and gate version.
Editing a previously skipped note into a task makes it eligible on the next scan.
Existing manual or published tags retain their normal terminal handling.

The gate uses two read-only public files from
`MoritzLaurer/deberta-v3-large-zeroshot-v2.0` at revision
`cf44676c28ba7312e5c5f8f8d2c22b3e0c9cdae2`. Place them in
`/opt/tara/task-gate/cf44676/` and verify SHA-256 before activation.

| File | SHA-256 |
| --- | --- |
| model.safetensors | 2031ec34340911b2cecf4f95f5e24db91b2a5d7ea0fa1e704e9cd6d61585e477 |
| tokenizer.json | 05402ffae6dd382a8491b1d29bfc139bec5d332662e86a026f433ce54c25c202 |

Install the two wheels listed in `task-gate-requirements.txt` with
`/opt/tara/venv/bin/python -m pip install --only-binary=:all: --no-deps --target /opt/tara/task-gate/runtime -r deploy/lightsail/task-gate-requirements.txt`.
Keep these directories root-owned and readable by the service. The CPU implementation
uses Tara's existing NumPy and SciPy, reads the original weights one matrix at a
time, and averages the same three pairs of entailment scores as the benchmark.
Tara's downstream ratings ensemble still uses its configured OpenAI Decisions connection.

### Notion task-rating trigger

Tara accepts `page.created` and `page.properties_updated` at
`POST /webhooks/notion/task-ratings`. Configure the existing task board connection
with those two subscriptions and the worker's public HTTPS address. The systemd
settings `TARA_RATING_WORKSPACE`, `TARA_RATING_INTEGRATION` and
`TARA_RATING_SOURCE` identify the workspace, connection and board data source.
For the integration, use the webhook payload’s authenticated `integration_id`.
The `/users/me` endpoint returns a separate bot-user ID. The existing Notion
database setting identifies the board.

Start with `TARA_RATING_TRIGGER=parallel` during enrollment. An operator opens a
short enrollment window in the private `DATA_DIR/rating-webhooks/events.sqlite3`
store by setting `enrollment.armed_until` to a Unix deadline while
`trusted=0 AND token IS NULL`. The first verification request stores a candidate.
Submit it privately in the connection's **Verify subscription** dialog. Set
`enrollment.trusted=1, armed_until=0` only after Notion confirms verification.
The candidate doubles as the signing key. Exclude it from diagnostics and
protect the store and its backups as credentials.

During acceptance testing, put only the disposable test card's dashed page ID in
`enrollment.trial_page` so polling cannot supply its ratings. Verify that creating
the blank card leaves both tags empty, naming it triggers a rating, and Tara's
own tag edit does not trigger a second rating. Use `receipts` and `outcomes` for
event and rating counts. Restore the trial field to NULL and trash the test card.
After this live check, switch to `TARA_RATING_TRIGGER=webhook`, reload systemd,
restart Tara, and verify its health and webhook-mode startup marker.

In webhook mode each accepted event commits to a local SQLite queue before the
HTTP acknowledgement. Repeated event IDs are idempotent. Multiple edits to one
page defer its read until eight seconds after the latest accepted edit. Tara
reads the current page, applies the existing task gate and rating rules, and
recovers outstanding work from disk after restarts. There is no periodic Notion
rating scan in this mode. To roll back the trigger, select `parallel` and restart
the service with the same data directory.
