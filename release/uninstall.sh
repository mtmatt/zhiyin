#!/bin/bash
# Removes 知音 installed from its .pkg. Run it as yourself (not with sudo):
# it asks for an administrator password only to delete the app.
#
#   "/Library/Input Methods/Zhiyin.app/Contents/Resources/uninstall.sh" [--purge]
#
# It disables the input source (the app's own --unregister), unloads the
# login agent, stops the input method and its ranking daemon (which saves
# first), deletes the login agent /Library/LaunchAgents/
# org.zhiyin.engine.app.plist and /Library/Input Methods/Zhiyin.app, and
# forgets the package.
# Your learned words, settings and typing log (if you turned it on) stay in
# ~/Library/Application Support/Zhiyin, for a later install; --purge deletes
# that folder too, and a typing log kept elsewhere (settings.py log PATH) with
# its monthly files. A sync folder (ime/sync.py), which holds the learned
# words while sync is on, is never touched.
# Afterwards remove 知音 from System Settings → Keyboard → Input Sources if it
# is still listed (it goes for good at the next login).
set -uo pipefail

APP="/Library/Input Methods/Zhiyin.app"
SUPPORT="$HOME/Library/Application Support/Zhiyin"
PURGE=
case "${1:-}" in
  "") ;;
  --purge) PURGE=1 ;;
  *) echo "usage: $0 [--purge]" >&2; exit 2 ;;
esac
if [ "$(id -u)" = 0 ]; then
  echo "run this as yourself, not as root: it works on your login session" >&2
  exit 1
fi

# Leave this folder first: the script may be running from inside the app.
cd /
if [ -x "$APP/Contents/MacOS/Zhiyin" ]; then
  "$APP/Contents/MacOS/Zhiyin" --unregister || true
fi
launchctl bootout "gui/$(id -u)/org.zhiyin.engine.app" 2>/dev/null || true
launchctl bootout "gui/$(id -u)/org.zhiyin.register" 2>/dev/null || true
pkill -x Zhiyin && echo "stopped the input method"
if pkill -TERM -f 'Zhiyin\.app/Contents/Resources/engine/ime/server\.py'; then
  echo "stopped the ranking daemon (it saves your counts first)"
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    pgrep -f 'Zhiyin\.app/Contents/Resources/engine/ime/server\.py' >/dev/null || break
    sleep 0.5
  done
fi

if [ -d "$APP" ]; then
  echo "deleting $APP and its login agent (administrator password needed)"
  sudo rm -rf "$APP" || { echo "could not delete $APP" >&2; exit 1; }
fi
sudo rm -f /Library/LaunchAgents/org.zhiyin.engine.app.plist
sudo pkgutil --forget org.zhiyin.inputmethod.pkg >/dev/null 2>&1 || true

# Reads one string setting of config.json ("" if absent or not a string).
setting() {
  [ -f "$SUPPORT/config.json" ] || return 0
  [ "$(plutil -type "$1" "$SUPPORT/config.json" 2>/dev/null)" = string ] || return 0
  plutil -extract "$1" raw -o - "$SUPPORT/config.json" 2>/dev/null
}
LOG="$(setting log)"
case "$LOG" in "~/"*) LOG="$HOME/${LOG#"~/"}" ;; esac
SYNC_DIR="$(setting sync_dir)"

if [ -n "$PURGE" ]; then
  # A typing log at a path of its own: it and its monthly files
  # (ime_log-YYYY-MM.jsonl beside it; see rotate_log in ime/server.py).
  if [ -n "$LOG" ] && [ "${LOG#/}" != "$LOG" ]; then
    stem="$LOG"; ext=""
    case "${LOG##*/}" in *.*) stem="${LOG%.*}"; ext=".${LOG##*.}" ;; esac
    for f in "$LOG" "$stem"-[0-9][0-9][0-9][0-9]-[0-9][0-9]"$ext"; do
      if [ -f "$f" ]; then
        rm -f "$f" && echo "deleted the typing log $f"
      fi
    done
  elif [ -n "$LOG" ]; then
    echo "kept the typing log $LOG (not a full path); delete it yourself"
  fi
  rm -rf "$SUPPORT" && echo "deleted $SUPPORT (learned words, settings, typing log)"
else
  echo "kept $SUPPORT (learned words, settings); --purge deletes it"
  if [ -n "$LOG" ]; then
    echo "kept the typing log ($LOG); --purge deletes it"
  fi
fi
if [ -n "$SYNC_DIR" ]; then
  echo "kept the sync folder $SYNC_DIR, which holds your learned words while sync is on"
fi
echo "知音 is removed. If it is still in System Settings → Keyboard → Input Sources, remove it there."
