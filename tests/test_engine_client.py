"""Regression tests for macOS EngineClient IPC reliability (prevents raw-Zhuyin dumps)."""

import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest


class _MockServer(socketserver.ThreadingUnixStreamServer):
    allow_reuse_address = True

    def __init__(self, path):
        self.seq = 0
        self.dropped = False
        self.lock = threading.Lock()
        super().__init__(path, _MockHandler)


class _MockHandler(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            req = json.loads(line)
            if req.get("drop_once"):
                with self.server.lock:
                    if not self.server.dropped:
                        self.server.dropped = True
                        return  # close socket immediately without replying
            delay_ms = req.get("delay_ms", 0)
            if delay_ms:
                time.sleep(delay_ms / 1000.0)
            with self.server.lock:
                self.server.seq += 1
                seq = self.server.seq
            reply = {"ok": True, "candidates": ["有時候", "有時後"], "total": 2, "seq": seq}
            self.wfile.write((json.dumps(reply, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("swiftc"), "needs macOS and swiftc")
class TestEngineClient(unittest.TestCase):
    def test_cross_controller_handoff_timeout_and_reconnect(self):
        tests = Path(__file__).resolve().parent
        mac = tests.parent / "ime" / "macos"
        with tempfile.TemporaryDirectory() as folder:
            sock_path = os.path.join(folder, "mock.sock")
            server = _MockServer(sock_path)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                main = Path(folder) / "main.swift"
                program = Path(folder) / "check-engine-client"
                shutil.copyfile(tests / "EngineClientTest.swift", main)
                subprocess.run(
                    ["swiftc", "-swift-version", "5", mac / "EngineClient.swift", main, "-o", program],
                    check=True,
                )
                result = subprocess.run(
                    [program, sock_path],
                    capture_output=True, text=True, timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "OK")
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
