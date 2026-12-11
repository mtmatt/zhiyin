#!/bin/bash
# Builds build/macos/Zhiyin.app (知音), ad-hoc signed. Installing is
# separate: copy the app into ~/Library/Input Methods/ (see ime/README.md).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
APP="$ROOT/build/macos/Zhiyin.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

# The same sources and flags as release/build_app.sh.
swiftc -O -swift-version 5 -target arm64-apple-macos14.0 \
  -framework Cocoa -framework InputMethodKit -framework Carbon \
  "$HERE/main.swift" "$HERE/InputController.swift" \
  "$HERE/CandidatePanel.swift" "$HERE/EngineClient.swift" "$HERE/Setup.swift" \
  "$HERE/UpdateChecker.swift" \
  -o "$APP/Contents/MacOS/Zhiyin"

sed -e "s|__PYTHON__|$ROOT/.venv/bin/python|" \
    -e "s|__SERVER__|$ROOT/ime/server.py|" \
    "$HERE/Info.plist" > "$APP/Contents/Info.plist"
# A new build number each build: macOS caches an input method's icon per
# version, and would otherwise keep showing the old one.
plutil -replace CFBundleVersion -string "$(date +%Y%m%d%H%M%S)" "$APP/Contents/Info.plist"
plutil -lint "$APP/Contents/Info.plist" >/dev/null

swift "$HERE/make_icon.swift" "$APP/Contents/Resources/icon.tiff"
codesign --force --sign - "$APP"
echo "built $APP"
if [ -d "/Library/Input Methods/Zhiyin.app" ]; then
  # Its login agent's daemon would serve this build too (ime/README.md).
  echo "warning: the installed 知音 package is in /Library/Input Methods/; remove it" \
       "(its Contents/Resources/uninstall.sh) before installing this build" >&2
fi
