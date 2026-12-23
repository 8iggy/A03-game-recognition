"""顶部经济 / 版本化数据表 / LLM / 公告解析 / 复盘写文件。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from infer.patch import parse_changes
from infer.report import write_report
from recog.top_economy import TopEconomyRecognizer, parse_diff
from state.datasets import VersionMismatch, load, versions
from state.store import MatchStore


class TestTopEconomy(unittest.TestCase):
    def test_parse_diff(self):
        self.assertEqual(parse_diff("+1.2k"), 1200)
        self.assertEqual(parse_diff("800"), 800)
        self.assertEqual(parse_diff("-800"), -800)
        self.assertEqual(parse_diff("落后 3000"), -3000)
        self.assertEqual(parse_diff("领先1.2万"), 12000)
        self.assertIsNone(parse_diff(""))
        self.assertIsNone(parse_diff("?"))
        self.assertIsNone(parse_diff("不知道"))

    def test_recognizer(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        layout = {"fields": {"diff": [0.0, 0.0, 0.5, 0.5]}}

        def reader(crop):
            return [([(0, 0), (9, 0), (9, 9), (0, 9)], "+800", 0.9)]

        rec = TopEconomyRecognizer(layout=layout, every=2.0, reader=reader)
        self.assertTrue(rec.enabled)
        out = rec.process(frame, 0.0)
        self.assertIsNotNone(out)
        self.assertEqual(out.diff, 800)
        # 节流：2 秒内的下一帧不再读
        self.assertIsNone(rec.process(frame, 0.5))
        self.assertIsNotNone(rec.process(frame, 2.1))

    def test_disabled_without_layout(self):
        rec = TopEconomyRecognizer(layout={"fields": {}})
        self.assertFalse(rec.enabled)
        self.assertIsNone(rec.process(np.zeros((10, 10, 3), np.uint8), 0.0))

    def test_reader_failure_is_silent(self):
        def reader(crop):
            raise RuntimeError("ocr 崩了")

        rec = TopEconomyRecognizer(layout={"fields": {"diff": [0, 0, 0.5, 0.5]}},
                                   reader=reader)
        self.assertIsNone(rec.process(np.zeros((100, 100, 3), np.uint8), 0.0))


class TestDatasets(unittest.TestCase):
    def test_load_real_table(self):
        ds = load("heroes.json")
        self.assertTrue(ds.version)
        self.assertTrue(ds.data["heroes"])

    def test_version_mismatch(self):
        with self.assertRaises(VersionMismatch):
            load("heroes.json", version="不存在的版本")

    def test_versions_listing(self):
        v = versions()
        self.assertIn("heroes.json", v)
        self.assertTrue(v["heroes.json"])


class FakeClient:
    def __init__(self, reply, enabled=True):
        self.reply = reply
        self.enabled = enabled

    def complete(self, prompt, image=None, max_tokens=512):
        return self.reply


class TestPatchParse(unittest.TestCase):
    def test_fenced_json_with_invalid_entries(self):
        reply = """```json
        [
          {"table": "hero_tags.json", "path": ["tags"], "op": "set",
           "key": "马超", "value": ["位移"], "source": "2026-12 公告"},
          {"table": "../evil.json", "path": ["x"], "op": "set", "value": 1},
          {"table": "heroes.json", "path": ["heroes"], "op": "add"},
          {"table": "heroes.json", "path": ["../x"], "op": "add", "value": "A"}
        ]
        ```"""
        out = parse_changes("公告", FakeClient(reply))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["key"], "马超")

    def test_disabled_client(self):
        self.assertEqual(parse_changes("公告", FakeClient("[]", enabled=False)), [])

    def test_garbage_reply(self):
        self.assertEqual(parse_changes("公告", FakeClient("我觉得应该有改动")), [])


class TestReportWrite(unittest.TestCase):
    def test_write_report(self):
        with tempfile.TemporaryDirectory() as d:
            store = MatchStore(Path(d) / "m.db")
            mid = store.begin("samples/a.mp4")
            store.finish(mid, 60.0, roster={("blue", 0): "关羽"})
            out = write_report(store, mid, Path(d) / "reports")
            self.assertIsNotNone(out)
            text = Path(out).read_text(encoding="utf-8")
            self.assertIn(f"# 对局 #{mid}", text)
            store.close()

    def test_missing_match(self):
        with tempfile.TemporaryDirectory() as d:
            store = MatchStore(Path(d) / "m.db")
            self.assertIsNone(write_report(store, 999, Path(d) / "reports"))
            store.close()


if __name__ == "__main__":
    unittest.main()
