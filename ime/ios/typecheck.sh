#!/bin/bash
# Typecheck both targets against the installed iOS SDKs, without XcodeGen, an
# XCFramework or a signing identity. Warnings count as errors.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
IOS="$ROOT/ime/ios"
VERSION="${IOS_DEPLOYMENT_TARGET:-16.0}"
CACHE="$ROOT/build/cache/ios-typecheck"

# Usage: check <target name> <SDK> <triple> [swiftc argument ...]
check() {
  local name="$1" sdk="$2" triple="$3"
  shift 3
  xcrun --sdk "$sdk" swiftc -typecheck -swift-version 5 -warnings-as-errors \
    -sdk "$(xcrun --sdk "$sdk" --show-sdk-path)" -target "$triple" \
    -module-cache-path "$CACHE" -module-name "$name" "$@"
  echo "OK: $name ($triple)"
}

pids=()
for pair in "iphonesimulator arm64-apple-ios$VERSION-simulator" "iphoneos arm64-apple-ios$VERSION"; do
  read -r sdk triple <<< "$pair"
  check ZhiyinKeyboard "$sdk" "$triple" -application-extension -I "$ROOT/rust/zhiyin-core/include" \
    "$IOS"/Shared/*.swift "$IOS"/KeyboardExtension/*.swift "$ROOT/ime/macos/Punctuation.swift" &
  pids+=($!)
  check Zhiyin "$sdk" "$triple" "$IOS/Shared/ZhiyinData.swift" "$IOS"/HostApp/*.swift &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
