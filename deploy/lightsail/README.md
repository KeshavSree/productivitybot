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
