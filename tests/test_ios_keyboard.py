"""Check the iOS keyboard: its logic on macOS against a stand-in engine, its
Swift against the iOS SDKs, and that it asks for no Full Access."""

import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
IOS = ROOT / "ime" / "ios"


def has_ios_sdk():
    if sys.platform != "darwin" or not shutil.which("xcrun"):
        return False
    return all(
        subprocess.run(["xcrun", "--sdk", sdk, "--show-sdk-path"], capture_output=True).returncode == 0
        for sdk in ("iphoneos", "iphonesimulator")
    )


class TestInfo(unittest.TestCase):
    def test_keyboard_asks_for_no_full_access(self):
        info = plistlib.loads((IOS / "KeyboardExtension" / "Info.plist").read_bytes())
        extension = info["NSExtension"]
        self.assertEqual(extension["NSExtensionPointIdentifier"], "com.apple.keyboard-service")
        self.assertIs(extension["NSExtensionAttributes"]["RequestsOpenAccess"], False)


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("swiftc"), "needs macOS and swiftc")
class TestLogic(unittest.TestCase):
    def test_engine_wrapper_and_types(self):
        include = ROOT / "rust" / "zhiyin-core" / "include"
        sources = [
            IOS / "Shared" / "MemoryPressurePolicy.swift",
            IOS / "Shared" / "ZhiyinCoreEngine.swift",
            IOS / "Shared" / "ZhiyinData.swift",
            IOS / "KeyboardExtension" / "ComposingBuffer.swift",
            IOS / "KeyboardExtension" / "KeyboardLayout.swift",
        ]
        with tempfile.TemporaryDirectory() as folder:
            stub, main = Path(folder) / "stub.o", Path(folder) / "main.swift"
            program = Path(folder) / "check-ios-keyboard"
            shutil.copyfile(ROOT / "tests" / "ZhiyinCoreEngineTest.swift", main)
            subprocess.run(
                ["clang", "-c", "-mmacosx-version-min=13.0", "-I", include, ROOT / "tests" / "ios" / "zhiyin_core_stub.c", "-o", stub],
                check=True,
            )
            subprocess.run(
                ["swiftc", "-swift-version", "5", "-I", include, *sources, main, stub, "-o", program],
                check=True,
            )
            result = subprocess.run(
                [program], env=dict(os.environ, TMPDIR=folder), capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "OK")


@unittest.skipUnless(has_ios_sdk(), "needs Xcode with the iOS SDKs")
class TestTypecheck(unittest.TestCase):
    def test_both_targets(self):
        result = subprocess.run([IOS / "typecheck.sh"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
