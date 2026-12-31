#!/bin/bash
# Builds, signs, packages and notarizes a release of 知音:
#   build_app.sh -> sign.sh -> pkg.sh -> notarize.sh
# leaving build/dist/Zhiyin-<version>.pkg, then prints the command that would
# publish it on GitHub (not run: publishing is the maintainer's call).
#
# Usage: release/release.sh [VERSION]   (default: release/VERSION)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VERSION="${1:-$(tr -d '[:space:]' < "$HERE/VERSION")}"
PKG="$ROOT/build/dist/Zhiyin-$VERSION.pkg"

unset ZHIYIN_DIST_DIR  # the steps after build_app.sh take the app from build/dist/
"$HERE/build_app.sh" "$VERSION"
"$HERE/sign.sh" "$ROOT/build/dist/Zhiyin.app"
"$HERE/pkg.sh" "$ROOT/build/dist/Zhiyin.app"
"$HERE/notarize.sh" "$PKG"

SHA="$(shasum -a 256 "$PKG" | awk '{print $1}')"
cat <<MSG

Release $VERSION is ready: $PKG
SHA-256: $SHA

To publish it (after installing it on a clean account to try it), tag the
commit it was built from and upload the package:

  git tag v$VERSION && git push origin v$VERSION
  gh release create v$VERSION "$PKG" --title "知音 $VERSION" \\
    --notes "Apple silicon, macOS $(plutil -extract LSMinimumSystemVersion raw "$ROOT/build/dist/Zhiyin.app/Contents/Info.plist") 以上。SHA-256: $SHA"
MSG
