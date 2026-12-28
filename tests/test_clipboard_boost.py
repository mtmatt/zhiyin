"""Check that activating the macOS input method leaves the clipboard alone."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("swiftc"), "needs macOS and swiftc")
class TestClipboardBoost(unittest.TestCase):
    def test_activation_does_not_query_clipboard(self):
        tests = Path(__file__).resolve().parent
        mac = tests.parent / "ime" / "macos"
        sources = [
            "InputController.swift", "CandidatePanel.swift", "Punctuation.swift",
            "ScreenReader.swift", "ScreenText.swift", "UpdateChecker.swift",
        ]
        with tempfile.TemporaryDirectory() as folder:
            main = Path(folder) / "main.swift"
            program = Path(folder) / "check-clipboard"
            shutil.copyfile(tests / "ClipboardBoostTest.swift", main)
            subprocess.run(
                ["swiftc", "-swift-version", "5", *(mac / name for name in sources), main, "-o", program],
                check=True,
            )
            result = subprocess.run(
                [program], env=dict(os.environ, CFFIXED_USER_HOME=folder),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "OK")
