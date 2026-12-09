#!/bin/bash
# Installs a launchd agent that starts the ranking daemon (ime/server.py) at
# login and starts it again if it crashes, so it is ready before the first
# keystroke. `ime/agent.sh uninstall` removes it. The input method still starts
# the daemon itself when it finds none running (e.g. after ime/sync.py).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LABEL=org.zhiyin.engine
OLD_LABEL=org.bestjuein.engine
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
SUPPORT="$HOME/Library/Application Support/Zhiyin"
DOMAIN="gui/$(id -u)"

case "${1:-install}" in
install)
  # The installed package's app (release/) runs its own daemon at login, from
  # its login agent; it and this one would race for the same lock and socket,
  # and whichever won would serve both. The two setups cannot coexist.
  if [ -d "/Library/Input Methods/Zhiyin.app" ]; then
    echo "the installed 知音 package is in /Library/Input Methods/Zhiyin.app;" >&2
    echo "remove it first: \"/Library/Input Methods/Zhiyin.app/Contents/Resources/uninstall.sh\"" >&2
    exit 1
  fi
  # The agent from before the rename to 知音: its daemon would keep running.
  launchctl bootout "$DOMAIN/$OLD_LABEL" 2>/dev/null || true
  rm -f "$HOME/Library/LaunchAgents/$OLD_LABEL.plist"
  mkdir -p "$HOME/Library/LaunchAgents" "$SUPPORT"
  TMP="$(mktemp)"
  cat > "$TMP" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>$LABEL</string>
	<key>ProgramArguments</key>
	<array>
		<string>$ROOT/.venv/bin/python</string>
		<string>$ROOT/ime/server.py</string>
	</array>
	<key>WorkingDirectory</key>
	<string>$ROOT</string>
	<key>RunAtLoad</key>
	<true/>
	<!-- Restart after a crash, not after a clean exit (stopped by ime/sync.py,
	     or "another daemon is running"). -->
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>ThrottleInterval</key>
	<integer>10</integer>
	<key>ProcessType</key>
	<string>Interactive</string>
	<key>StandardOutPath</key>
	<string>$SUPPORT/server.log</string>
	<key>StandardErrorPath</key>
	<string>$SUPPORT/server.log</string>
</dict>
</plist>
XML
  plutil -lint "$TMP" >/dev/null  # a bad file never reaches LaunchAgents
  mv "$TMP" "$PLIST"
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  # A reinstall can race the old instance still exiting: wait for it, retry once.
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || break
    sleep 0.5
  done
  launchctl bootstrap "$DOMAIN" "$PLIST" || { sleep 2; launchctl bootstrap "$DOMAIN" "$PLIST"; }
  echo "installed $PLIST (starts at login)"
  ;;
uninstall)
  launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "removed $LABEL"
  ;;
*)
  echo "usage: $0 [install|uninstall]" >&2
  exit 2
  ;;
esac
