"""One-time desktop OAuth consent for Tara's Lightsail Google Calendar writer."""
import argparse
import json
import os
from pathlib import Path

SCOPE = "https://www.googleapis.com/auth/calendar.events.owned"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("desktop_client", type=Path)
    parser.add_argument("output", type=Path, help="New private credential file outside the checkout")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Choose an output location outside the repository")
    if args.output.exists():
        parser.error("Choose a new output file")
    from google_auth_oauthlib.flow import InstalledAppFlow
    flow = InstalledAppFlow.from_client_secrets_file(str(args.desktop_client), scopes=[SCOPE],
                                                     autogenerate_code_verifier=True)
    if flow.client_type != "installed":
        parser.error("Use a Desktop app OAuth client")
    creds = flow.run_local_server(host="127.0.0.1", port=0, prompt="consent", timeout_seconds=300,
                                  authorization_prompt_message=None,
                                  success_message="Tara Calendar authorization complete. You can close this tab.")
    if not creds.refresh_token:
        parser.error("Google did not return offline access")
    # Save only fields needed by the server. Never print tokens or replace an existing credential.
    payload = {key: getattr(creds, key) for key in ("client_id", "client_secret", "refresh_token")}
    with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as fp:
        json.dump(payload, fp)


if __name__ == "__main__":
    main()
