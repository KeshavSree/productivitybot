#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app="$HOME/Applications/Tara Capture.app"
agent="$HOME/Library/LaunchAgents/com.tara.capture.plist"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
mkdir -p "$build/Tara Capture.app/Contents/MacOS"
cp Info.plist "$build/Tara Capture.app/Contents/"
swiftc -O CalendarInput.swift main.swift -o "$build/Tara Capture.app/Contents/MacOS/TaraCapture"
codesign --force --sign - "$build/Tara Capture.app"
mkdir -p "$HOME/Applications" "$HOME/Library/LaunchAgents"
if [[ -e "$app" ]] && [[ "$(defaults read "$app/Contents/Info.plist" CFBundleIdentifier)" != com.tara.capture ]]; then exit 1; fi
uid_domain="gui/$(id -u)"
if launchctl print "$uid_domain/com.tara.capture" >/dev/null 2>&1; then launchctl bootout "$uid_domain/com.tara.capture"; fi
ditto "$build/Tara Capture.app" "$app"
python3 - "$agent" "$app/Contents/MacOS/TaraCapture" <<'PY'
import plistlib, sys
from pathlib import Path
path = Path(sys.argv[1])
tmp = path.with_suffix('.new')
tmp.write_bytes(plistlib.dumps(dict(Label='com.tara.capture',ProgramArguments=[sys.argv[2]],RunAtLoad=True,KeepAlive={'SuccessfulExit':False},ProcessType='Interactive')))
tmp.replace(path)
PY
launchctl bootstrap "$uid_domain" "$agent"
