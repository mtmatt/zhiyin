"""Check punctuation key handling in an isolated macOS client."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("swiftc"), "needs macOS and swiftc")
class TestPunctuation(unittest.TestCase):
    def test_marked_text_and_key_handling(self):
        tests = Path(__file__).resolve().parent
        mac = tests.parent / "ime" / "macos"
        sources = [
            "InputController.swift", "CandidatePanel.swift", "Punctuation.swift",
            "ScreenReader.swift", "ScreenText.swift", "UpdateChecker.swift",
        ]
        with tempfile.TemporaryDirectory() as folder:
            main = Path(folder) / "main.swift"
            program = Path(folder) / "check-punctuation"
            shutil.copyfile(tests / "PunctuationTest.swift", main)
            subprocess.run(
                ["swiftc", "-swift-version", "5", *(mac / name for name in sources), main, "-o", program],
                check=True,
            )
            result = subprocess.run(
                [program], env=dict(os.environ, CFFIXED_USER_HOME=folder),
                capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "OK")


if __name__ == "__main__":
    unittest.main()
