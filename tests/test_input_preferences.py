"""Check the composition display, the shortcuts, and the windows for them and the user's words on macOS."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("swiftc"), "needs macOS and swiftc")
class TestInputPreferences(unittest.TestCase):
    def test_composition_shortcuts_and_windows(self):
        tests = Path(__file__).resolve().parent
        mac = tests.parent / "ime" / "macos"
        sources = [
            "InputController.swift", "CandidatePanel.swift", "Punctuation.swift",
            "ScreenReader.swift", "ScreenText.swift", "UpdateChecker.swift",
        ]
        with tempfile.TemporaryDirectory() as folder:
            main = Path(folder) / "main.swift"
            program = Path(folder) / "check-input-preferences"
            shutil.copyfile(tests / "InputPreferencesTest.swift", main)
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
