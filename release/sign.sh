#!/bin/bash
# Signs build/dist/Zhiyin.app (from build_app.sh) for notarization: any inner
# Mach-O files deepest first, then the app bundle itself, all with the hardened
# runtime and a secure timestamp (zero Python executables/entitlements in v1.0).
#
# Usage: release/sign.sh [APP]   (default: build/dist/Zhiyin.app)
# APP_IDENTITY overrides the signing identity (a Developer ID Application
# certificate in the login keychain).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
APP="${1:-$ROOT/build/dist/Zhiyin.app}"
IDENTITY="${APP_IDENTITY:-Developer ID Application: ShangJhe Li (B42C376LP8)}"
MAIN="$APP/Contents/MacOS/Zhiyin"

die() { echo "sign.sh: $*" >&2; exit 1; }
[ -d "$APP" ] || die "$APP not found: run release/build_app.sh first"
security find-identity -v -p codesigning | grep -qF "\"$IDENTITY\"" \
  || die "no valid signing identity \"$IDENTITY\" in the keychain"

sign() {  # sign FILE [codesign options...]
  local file=$1
  shift
  local try
  for try in 1 2 3; do
    codesign --force --timestamp --options runtime --sign "$IDENTITY" "$@" "$file" && return 0
    [ "$try" = 3 ] || { echo "sign.sh: retrying $file" >&2; sleep 2; }
  done
  return 1
}

xattr -cr "$APP"  # Finder info or quarantine flags break the signature
count=0
while IFS= read -r f; do
  [ "$f" = "$MAIN" ] && continue
  file -b "$f" | grep -q '^Mach-O' || continue
  sign "$f"
  count=$((count + 1))
done < <(find "$APP" -type f | awk -F/ '{ print NF "\t" $0 }' | sort -rn | cut -f2-)
echo "signed $count nested Mach-O files inside the app"

# The app last: its native executable and the seal over every file in the bundle.
sign "$APP"
codesign --verify --deep --strict --verbose=2 "$APP"
codesign -dv --verbose=2 "$APP" 2>&1 | grep -E '^(Identifier|TeamIdentifier|Runtime Version|Timestamp)='
echo "signed $APP"
