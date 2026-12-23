"""P5：SQLite 落盘 / 指标 / 复盘 / 版本差异 / 数据导入。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from infer.metrics import CoverageCounter, event_metrics
from state.events import EventStream
from state.economy import PlayerSnapshot, Snapshot
from state.store import MatchStore
from tools import review, version_diff
from tools.import_stats import parse_stats_csv, save_stats


def t(side="enemy", status="confirmed"):
    return SimpleNamespace(side=side, status=status)


class TestStore(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            store = MatchStore(Path(d) / "m.db")
            mid = store.begin("samples/a.mp4", started_at="2026-12-03T12:00:00")
            ev = EventStream()
            ev.emit(10.0, "track_missing", id=1, side="enemy", xy=(0.5, 0.5))
            ev.emit(16.0, "track_reacquired", id=1, side="enemy", missing_for=6.0,
                    forced=True)
            for e in ev.events:
                store.add_event(mid, e)
            store.add_snapshot(mid, Snapshot(12.0, [PlayerSnapshot("blue", 0, gold=5000)]))
            store.finish(mid, 65.0, roster={("blue", 0): "关羽"}, meta={"fps": 9.5})

            rows = store.matches()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["duration"], 65.0)
            self.assertIn("关羽", rows[0]["roster"])
            self.assertAlmostEqual(json.loads(rows[0]["meta"])["fps"], 9.5)

            evs = store.events(mid)
            self.assertEqual([e["kind"] for e in evs], ["track_missing", "track_reacquired"])
            self.assertTrue(evs[1]["data"]["forced"])

            snaps = store.snapshots(mid)
            self.assertEqual(snaps[0]["t"], 12.0)
            self.assertEqual(snaps[0]["data"]["players"][0]["gold"], 5000)
            store.close()


class TestMetrics(unittest.TestCase):
    def test_coverage(self):
        c = CoverageCounter()
        c.observe([t("enemy"), t("ally"), t("self", "missing")])
        c.observe([t("enemy", "missing")])
        r = c.report()
        self.assertEqual(c.frames, 2)
        self.assertAlmostEqual(r["enemy"]["frame_ratio"], 0.5)
        self.assertAlmostEqual(r["ally"]["frame_ratio"], 0.5)
        self.assertEqual(r["self"]["frame_ratio"], 0.0)

    def test_empty_coverage(self):
        r = CoverageCounter().report()
        self.assertEqual(r["enemy"], {"frame_ratio": 0.0, "avg_tracks": 0.0})

    def test_event_metrics(self):
        ev = EventStream()
        ev.emit(1.0, "track_missing", id=1)
        ev.emit(2.0, "track_missing", id=2)
        ev.emit(5.0, "track_reacquired", id=1, missing_for=4.0)
        ev.emit(9.0, "track_reacquired", id=2, missing_for=7.0, forced=True)
        m = event_metrics(ev.events)
        self.assertEqual(m["missing"], 2)
        self.assertEqual(m["reacquired"], 2)
        self.assertEqual(m["forced"], 1)
        self.assertAlmostEqual(m["mean_missing_for"], 5.5)
        self.assertAlmostEqual(m["reacquire_rate"], 1.0)


class TestReview(unittest.TestCase):
    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            store = MatchStore(Path(d) / "m.db")
            mid = store.begin("samples/a.mp4", started_at="2026-12-03T12:00:00")
            ev = EventStream()
            ev.emit(10.0, "track_missing", id=1, side="enemy")
            ev.emit(16.0, "track_reacquired", id=1, side="enemy", missing_for=6.0)
            for e in ev.events:
                store.add_event(mid, e)
            store.finish(mid, 60.0, roster={("blue", 0): "关羽"})
            text = review.build_report(store, mid)
            self.assertIn(f"# 对局 #{mid}", text)
            self.assertIn("关羽", text)
            self.assertIn("消失事件 1 次", text)
            self.assertIn("track_missing", text)
            store.close()


class TestVersionDiff(unittest.TestCase):
    def test_preview_does_not_write(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "heroes.json"
            p.write_text(json.dumps({"version": "old", "heroes": ["A"]}), encoding="utf-8")
            changes = [{"table": "heroes.json", "path": ["heroes"], "op": "add", "value": "B"}]
            preview = version_diff.apply_changes(changes, d, apply=False)
            self.assertEqual(preview[0]["new"], "B")
            self.assertEqual(json.loads(p.read_text(encoding="utf-8")), {"version": "old", "heroes": ["A"]})

    def test_apply_writes_and_backs_up(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "heroes.json"
            p.write_text(json.dumps({"version": "old", "heroes": ["A"]}), encoding="utf-8")
            changes = [{"table": "heroes.json", "path": ["heroes"], "op": "add", "value": "B"}]
            version_diff.apply_changes(changes, d, apply=True, today="2026-12-03")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(data["heroes"], ["A", "B"])
            self.assertEqual(data["version"], "2026-12-03")
            self.assertTrue((Path(d) / "heroes.json.bak").exists())

    def test_set_and_remove(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tags.json"
            p.write_text(json.dumps({"tags": {"A": ["x"]}}), encoding="utf-8")
            version_diff.apply_changes(
                [{"table": "tags.json", "path": ["tags"], "op": "set", "key": "A", "value": ["y"]}],
                d, apply=True, today="2026-12-03")
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["tags"]["A"], ["y"])
            version_diff.apply_changes(
                [{"table": "tags.json", "path": ["tags"], "op": "remove", "key": "A"}],
                d, apply=True, today="2026-12-03")
            self.assertNotIn("A", json.loads(p.read_text(encoding="utf-8"))["tags"])

    def test_bad_table_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(version_diff.DiffError):
                version_diff.apply_changes([{"table": "../x.json", "op": "add", "value": 1}], d)


class TestImportStats(unittest.TestCase):
    def test_parse(self):
        stats = parse_stats_csv("英雄,ban,选择率\n马超,42%,8%\n貂蝉,0.25,0.1\n坏行\n")
        self.assertAlmostEqual(stats["bans"]["马超"], 0.42)
        self.assertAlmostEqual(stats["picks"]["马超"], 0.08)
        self.assertAlmostEqual(stats["bans"]["貂蝉"], 0.25)
        self.assertNotIn("英雄", stats["bans"])

    def test_save(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ban_priors.json"
            save_stats(parse_stats_csv("马超,42%,8%"), p, "test.csv")
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertFalse(data["verified"])
            self.assertEqual(data["source"], "test.csv")
            self.assertAlmostEqual(data["bans"]["马超"], 0.42)


if __name__ == "__main__":
    unittest.main()
