"""P2 推断层：兵线 / 野区 / 热力图。"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from infer import heatmap
from infer.jungle import JungleWatcher, summary as jungle_summary
from infer.lanes import LaneModel, summary as lane_summary


def track(side="enemy", x=0.5, y=0.5, missing_for=10.0, status="missing", history=()):
    return SimpleNamespace(side=side, x=x, y=y, missing_for=missing_for,
                           status=status, history=list(history))


class TestLanes(unittest.TestCase):
    def setUp(self):
        self.m = LaneModel()

    def test_pregame(self):
        r = self.m.at(0)
        self.assertTrue(r.pregame)
        self.assertEqual(r.next_spawn, 30.0)
        self.assertTrue(all(s.tier == "未出兵" for s in r.lanes.values()))

    def test_tiers_by_clock(self):
        self.assertEqual(self.m.at(31).lanes["上路"].tier, "我方半场")
        self.assertEqual(self.m.at(49).lanes["上路"].tier, "我方半场")
        self.assertEqual(self.m.at(53).lanes["上路"].tier, "河道")
        self.assertEqual(self.m.at(71).lanes["上路"].tier, "对方半场")
        # 新的一波出门时，仍取场上最前的那波
        self.assertEqual(self.m.at(61).lanes["上路"].tier, "河道")
        self.assertEqual(self.m.at(90).lanes["上路"].tier, "河道")

    def test_mid_lane_offset(self):
        self.assertEqual(self.m.at(49).lanes["中路"].tier, "河道")
        self.assertEqual(self.m.at(49).lanes["上路"].tier, "我方半场")

    def test_next_spawn(self):
        self.assertEqual(self.m.at(31).next_spawn, 60.0)
        self.assertEqual(self.m.at(61).next_spawn, 90.0)
        self.assertEqual(self.m.at(100).next_spawn, 120.0)

    def test_summary(self):
        s = lane_summary(self.m.at(49))
        self.assertIn("上", s)
        self.assertIn("兵线未出", lane_summary(self.m.at(1)))


class TestJungle(unittest.TestCase):
    def setUp(self):
        self.w = JungleWatcher(recent=60.0)

    def test_empty(self):
        r = self.w.observe(100.0, [])
        self.assertTrue(all(p.last_seen is None for p in r.areas))
        self.assertIn("无敌方", jungle_summary(r))

    def test_last_seen_per_area(self):
        # 红方上半野：x 0.55-0.86, y 0.10-0.40
        tr = track(history=[(90.0, 0.70, 0.20), (100.0, 0.70, 0.20)])
        r = self.w.observe(110.0, [tr])
        top = r.areas[0]
        self.assertEqual(top.name, "红方上半野")
        self.assertAlmostEqual(top.ago, 10.0)

    def test_old_observation_ignored(self):
        tr = track(history=[(10.0, 0.70, 0.20)])
        r = self.w.observe(200.0, [tr])
        self.assertTrue(all(p.last_seen is None for p in r.areas))

    def test_ally_ignored(self):
        tr = track(side="ally", history=[(100.0, 0.70, 0.20)])
        r = self.w.observe(101.0, [tr])
        self.assertTrue(all(p.last_seen is None for p in r.areas))


class TestHeatmap(unittest.TestCase):
    def test_combine_none_without_missing(self):
        self.assertIsNone(heatmap.combine([]))
        self.assertIsNone(heatmap.combine([track(status="confirmed")]))
        self.assertIsNone(heatmap.combine([track(missing_for=1.0)]))

    def test_combine_normalized(self):
        g = heatmap.combine([track(x=0.8, y=0.25, missing_for=6.0),
                             track(x=0.2, y=0.8, missing_for=12.0)])
        self.assertEqual(g.shape, (48, 48))
        self.assertAlmostEqual(float(g.sum()), 1.0, places=5)
        self.assertGreaterEqual(float(g.min()), 0.0)

    def test_rgba(self):
        g = heatmap.combine([track(x=0.8, y=0.25, missing_for=6.0)])
        img = heatmap.rgba(g)
        self.assertEqual(img.shape, (48, 48, 4))
        self.assertEqual(img.dtype, np.uint8)
        self.assertGreater(int(img[..., 3].max()), 0)

    def test_top_area(self):
        from infer.reach import quadrant
        tr = track(x=0.7, y=0.6, missing_for=6.0)
        g = heatmap.combine([tr])
        iy, ix = np.unravel_index(int(np.argmax(g)), g.shape)
        expected = quadrant((ix + 0.5) / 48, (iy + 0.5) / 48)
        self.assertEqual(heatmap.top_area(g, [tr]), expected)


if __name__ == "__main__":
    unittest.main()
