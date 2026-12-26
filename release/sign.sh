#!/bin/bash
# Signs build/dist/Zhiyin.app (from build_app.sh) for notarization: every
# Mach-O file inside it first, deepest first (the Python extension modules
# and libraries, then the Python executables, python3.12 and its copy zhiyind
# that runs the daemon, with release/python.entitlements),
# then the app itself, all with the hardened runtime and a secure timestamp.
#
# Usage: release/sign.sh [APP]   (default: build/dist/Zhiyin.app)
# APP_IDENTITY overrides the signing identity (a Developer ID Application
# certificate in the login keychain).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
APP="${1:-$ROOT/build/dist/Zhiyin.app}"
IDENTITY="${APP_IDENTITY:-Developer ID Application: ShangJhe Li (B42C376LP8)}"
ENTITLEMENTS="$HERE/python.entitlements"
MAIN="$APP/Contents/MacOS/Zhiyin"

die() { echo "sign.sh: $*" >&2; exit 1; }
[ -d "$APP" ] || die "$APP not found: run release/build_app.sh first"
security find-identity -v -p codesigning | grep -qF "\"$IDENTITY\"" \
  || die "no valid signing identity \"$IDENTITY\" in the keychain"

sign() {  # sign FILE [codesign options...]
  local file=$1
  shift
  # Apple's timestamp server and the keychain now and then fail one call
  # (errSecInternalComponent, "timestamp service is not available"): try
  # again a couple of times before giving up.
  local try
  for try in 1 2 3; do
    codesign --force --timestamp --options runtime --sign "$IDENTITY" "$@" "$file" && return 0
    [ "$try" = 3 ] || { echo "sign.sh: retrying $file" >&2; sleep 2; }
  done
  return 1
}

xattr -cr "$APP"  # Finder info or quarantine flags break the signature
# Every Mach-O file but the app's own executable, deepest path first, so a
# library is signed before anything that seals it. Symbolic links are left
# alone (their targets are signed).
count=0
while IFS= read -r f; do
  [ "$f" = "$MAIN" ] && continue
  file -b "$f" | grep -q '^Mach-O' || continue
  case "$f" in
    */Resources/python/bin/python3*)
      sign "$f" --identifier org.zhiyin.inputmethod.python --entitlements "$ENTITLEMENTS" ;;
    */Resources/python/bin/zhiyind)
      sign "$f" --identifier org.zhiyin.inputmethod.zhiyind --entitlements "$ENTITLEMENTS" ;;
    *)
      sign "$f" ;;
  esac
  count=$((count + 1))
done < <(find "$APP" -type f | awk -F/ '{ print NF "\t" $0 }' | sort -rn | cut -f2-)
echo "signed $count Mach-O files inside the app"

# The app last: its executable, and the seal over every file in the bundle.
sign "$APP"
codesign --verify --deep --strict --verbose=2 "$APP"
codesign -dv --verbose=2 "$APP" 2>&1 | grep -E '^(Identifier|TeamIdentifier|Runtime Version|Timestamp)='
echo "signed $APP"
