#!/bin/bash
# Packages the signed build/dist/Zhiyin.app (sign.sh) as
# build/dist/Zhiyin-<version>.pkg, signed with the Developer ID Installer
# identity: it installs the app to /Library/Input Methods/ (not relocatable:
# macOS looks for input methods there), runs scripts/preinstall and
# scripts/postinstall, and refuses to install on an Intel Mac or a macOS
# older than the app's LSMinimumSystemVersion.
#
# Usage: release/pkg.sh [APP] [OUT]   (default: build/dist/Zhiyin.app -> build/dist/Zhiyin-<version>.pkg)
# INSTALLER_IDENTITY overrides the signing identity.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
APP="${1:-$ROOT/build/dist/Zhiyin.app}"
IDENTITY="${INSTALLER_IDENTITY:-Developer ID Installer: ShangJhe Li (B42C376LP8)}"
PKG_ID=org.zhiyin.inputmethod.pkg

die() { echo "pkg.sh: $*" >&2; exit 1; }
[ -d "$APP" ] || die "$APP not found: run release/build_app.sh and release/sign.sh first"
codesign --verify --deep --strict "$APP" || die "$APP is not validly signed: run release/sign.sh"
security find-identity -v | grep -qF "\"$IDENTITY\"" \
  || die "no valid identity \"$IDENTITY\" in the keychain"
VERSION="$(plutil -extract CFBundleShortVersionString raw "$APP/Contents/Info.plist")"
MIN_MACOS="$(plutil -extract LSMinimumSystemVersion raw "$APP/Contents/Info.plist")"
OUT="${2:-$ROOT/build/dist/Zhiyin-$VERSION.pkg}"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/root" "$WORK/packages" "$WORK/resources"
ditto "$APP" "$WORK/root/Zhiyin.app"  # keeps the signature and permissions

cat > "$WORK/component.plist" <<XML
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<array>
	<dict>
		<key>RootRelativeBundlePath</key>
		<string>Zhiyin.app</string>
		<!-- Install to /Library/Input Methods even if a copy is elsewhere. -->
		<key>BundleIsRelocatable</key>
		<false/>
		<!-- Reinstalling the same or an older version must work too. -->
		<key>BundleIsVersionChecked</key>
		<false/>
		<key>BundleHasStrictIdentifier</key>
		<true/>
		<!-- Empty: write the new files into the installed app. With "upgrade"
		     the installer moves the old app away before it puts the new one
		     there; macOS looks for input methods in that gap and removes 知音
		     from the user's input sources. Files the new version lacks are
		     still deleted (the installer compares with the last receipt). -->
		<key>BundleOverwriteAction</key>
		<string></string>
	</dict>
</array>
</plist>
XML

pkgbuild --root "$WORK/root" --install-location "/Library/Input Methods" \
  --component-plist "$WORK/component.plist" --scripts "$HERE/scripts" \
  --identifier "$PKG_ID" --version "$VERSION" "$WORK/packages/Zhiyin.pkg"

# The page the installer shows last. The meta tag matters: without it the
# installer reads the file as Latin-1 and shows the Chinese as mojibake.
cat > "$WORK/resources/conclusion.html" <<'HTML'
<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8"></head>
<body style="font-family: -apple-system, sans-serif">
<h2>知音已安裝</h2>
<p><b>第一次安裝</b>：幾秒後 macOS 會打開「系統設定」，請確認加入「知音」。若未彈出確認視窗，請在「系統設定」→「鍵盤」→「輸入方式」→「編輯…」→「＋」→「繁體中文」選取「知音」並點按「加入」（通常不需要登出；若清單裡仍找不到，再登出並重新登入一次）。</p>
<p><b>更新版本後</b>：不需要登出，也不需要重新加入「知音」。安裝前就開著的 App 可能打不出字，在那個 App 裡先切到別的輸入法再切回「知音」，仍不行就結束（⌘Q）再重新打開那個 App。</p>
<p>第一次打字時會立即以詞頻提供候選字，同時在背景載入本機語言模型。輸入與排序全部在單一原生行程內於本機執行，平常不連網路（僅在手動點擊「檢查更新」或自行開啟「每日自動檢查更新」時會向 GitHub 查詢版本號）。</p>
<p>移除：在終端機執行 <code>"/Library/Input Methods/Zhiyin.app/Contents/Resources/uninstall.sh"</code>。</p>
</body></html>
HTML

cat > "$WORK/distribution.xml" <<XML
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>知音</title>
    <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
    <domains enable_anywhere="false" enable_currentUserHome="false" enable_localSystem="true"/>
    <volume-check>
        <allowed-os-versions>
            <os-version min="$MIN_MACOS"/>
        </allowed-os-versions>
    </volume-check>
    <conclusion file="conclusion.html" mime-type="text/html"/>
    <choices-outline>
        <line choice="default">
            <line choice="$PKG_ID"/>
        </line>
    </choices-outline>
    <choice id="default"/>
    <choice id="$PKG_ID" visible="false">
        <pkg-ref id="$PKG_ID"/>
    </choice>
    <pkg-ref id="$PKG_ID" version="$VERSION" onConclusion="none">Zhiyin.pkg</pkg-ref>
</installer-gui-script>
XML

rm -f "$OUT"
productbuild --distribution "$WORK/distribution.xml" --resources "$WORK/resources" \
  --package-path "$WORK/packages" --sign "$IDENTITY" --timestamp "$OUT"
pkgutil --check-signature "$OUT"
echo "built $OUT (next: release/notarize.sh $OUT)"
