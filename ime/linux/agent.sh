#!/bin/sh
# Install or remove a systemd user service that starts the ranking daemon at
# login and again if it crashes, so it is ready before the first keystroke.
#
# Usage: ime/linux/agent.sh install|uninstall
set -eu

here=$(cd "$(dirname "$0")/../.." && pwd)
unit=zhiyin-engine.service
dir=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
python=$here/.venv/bin/python

case "${1:-}" in
install)
    [ -x "$python" ] || { echo "no $python: create the virtual environment first" >&2; exit 1; }
    mkdir -p "$dir"
    cat > "$dir/$unit" <<EOF
[Unit]
Description=知音 (Zhiyin) ranking daemon

[Service]
ExecStart="$python" "$here/ime/server.py"
# Started again after a crash, not after a clean exit (a tool stopped it to
# change the counts: it starts it again itself).
Restart=on-failure
UMask=0077

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload
    systemctl --user enable --now "$unit"
    echo "installed and started $dir/$unit"
    ;;
uninstall)
    systemctl --user disable --now "$unit" 2>/dev/null || true
    rm -f "$dir/$unit"
    systemctl --user daemon-reload
    echo "removed $unit"
    ;;
*)
    echo "usage: $0 install|uninstall" >&2
    exit 2
    ;;
esac
