#!/bin/bash
# Notarizes a signed package (pkg.sh) with Apple, staples the ticket to it so
# Gatekeeper accepts it offline, and checks it as Gatekeeper will.
#
# Uses the credentials stored in the keychain under the profile
# "zhiyin-notary" (NOTARY_PROFILE overrides), made once with
#   xcrun notarytool store-credentials zhiyin-notary \
#       --apple-id <Apple ID e-mail> --team-id B42C376LP8
# which asks for an app-specific password (appleid.apple.com → Sign-In and
# Security → App-Specific Passwords). Nothing secret is in this repository.
#
# Usage: release/notarize.sh build/dist/Zhiyin-<version>.pkg
set -euo pipefail

PKG="${1:?usage: release/notarize.sh build/dist/Zhiyin-<version>.pkg}"
PROFILE="${NOTARY_PROFILE:-zhiyin-notary}"
die() { echo "notarize.sh: $*" >&2; exit 1; }
[ -f "$PKG" ] || die "$PKG not found"

echo "submitting $PKG (this takes a few minutes)"
OUT="$(mktemp)"
trap 'rm -f "$OUT"' EXIT
xcrun notarytool submit "$PKG" --keychain-profile "$PROFILE" --wait --output-format plist > "$OUT" \
  || true  # the status below decides; a failed submission prints no id
ID="$(plutil -extract id raw "$OUT" 2>/dev/null || true)"
STATUS="$(plutil -extract status raw "$OUT" 2>/dev/null || true)"
echo "submission ${ID:-?}: ${STATUS:-no status}"
if [ "$STATUS" != Accepted ]; then
  cat "$OUT" >&2
  if [ -n "$ID" ]; then
    echo "--- notarization log" >&2
    xcrun notarytool log "$ID" --keychain-profile "$PROFILE" >&2 || true
  fi
  die "not notarized"
fi

xcrun stapler staple "$PKG"
xcrun stapler validate "$PKG"
spctl -a -vv -t install "$PKG"
echo "notarized and stapled $PKG"
