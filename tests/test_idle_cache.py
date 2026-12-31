"""Tests for daemon idle MLX cache release in ime/server.py."""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "zhiyin"))


def _load_server_module():
    spec = importlib.util.spec_from_file_location("zhiyin_server_idle_test", os.path.join(ROOT, "ime", "server.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _StubLM:
    def __init__(self):
        self.calls = 0
        self.event = threading.Event()

    def release_idle_cache(self):
        self.calls += 1
        self.event.set()


class _StubPersonal:
    def snapshot_for_save(self):
        return None


class _StubEngine:
    def __init__(self):
        self.lm = _StubLM()
        self.personal = _StubPersonal()
        self.context = ""
        self.prev = ""
        self.after = ""

    def set_after(self, after):
        self.after = after or ""

    def observe_context(self, ctx, cut=None):
        pass

    def set_context(self, ctx, after=None, deleted=None):
        self.context = ctx
        return []

    def rank(self, symbols, raw_keys=None):
        return (["測試"], {"total": 1.0})


class TestIdleCacheRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = _load_server_module()

    def test_releases_once_after_idle_and_again_after_new_activity(self):
        engine = _StubEngine()
        svc = self.server.Service(engine, log_path=None, precompute=False, idle_cache_seconds=0.05)
        try:
            self.assertEqual(engine.lm.calls, 0)
            svc.begin_request()
            reply = svc.handle({"op": "rank", "symbols": "ㄘㄕ"})
            svc.end_request()
            self.assertTrue(reply["ok"])

            self.assertTrue(engine.lm.event.wait(timeout=1.0), "idle cache was not released")
            self.assertEqual(engine.lm.calls, 1)

            # Staying idle must not repeatedly trigger release_idle_cache().
            time.sleep(0.12)
            self.assertEqual(engine.lm.calls, 1)

            # New LM activity re-arms the idle release once.
            engine.lm.event.clear()
            svc.begin_request()
            svc.handle({"op": "rank", "symbols": "ㄘㄕ"})
            svc.end_request()
            self.assertTrue(engine.lm.event.wait(timeout=1.0), "idle cache did not re-arm")
            self.assertEqual(engine.lm.calls, 2)
        finally:
            svc.stop_background()
            if svc._idle_thread is not None:
                svc._idle_thread.join(timeout=1.0)
                self.assertFalse(svc._idle_thread.is_alive())

    def test_pending_request_defers_idle_release(self):
        engine = _StubEngine()
        svc = self.server.Service(engine, log_path=None, precompute=False, idle_cache_seconds=0.05)
        try:
            svc.mark_lm_activity()
            svc.begin_request()
            time.sleep(0.12)
            self.assertEqual(engine.lm.calls, 0, "must not release while a request is active")
            svc.end_request()
            self.assertTrue(engine.lm.event.wait(timeout=1.0), "should release after request completes")
            self.assertEqual(engine.lm.calls, 1)
        finally:
            svc.stop_background()
            if svc._idle_thread is not None:
                svc._idle_thread.join(timeout=1.0)


if __name__ == "__main__":
    unittest.main()
