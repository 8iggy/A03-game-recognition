"""P3：经济提醒 / 出装建议 / 数值解析。"""
from __future__ import annotations

import unittest

from infer.build import advise, damage_split, tag_counts
from infer.economy import EconomyAnalyst
from state.economy import PlayerSnapshot, Snapshot, parse_gold, parse_kda, parse_level


def snap(t, golds=None, items=None):
    golds = golds or {}
    items = items or {}
    players = []
    for side in ("blue", "red"):
        for slot in range(5):
            g = golds.get((side, slot), 3000)
            players.append(PlayerSnapshot(side, slot, gold=g, items=list(items.get((side, slot), []))))
    return Snapshot(t, players)


class TestParsers(unittest.TestCase):
    def test_gold(self):
        self.assertEqual(parse_gold("12345"), 12345)
        self.assertEqual(parse_gold("12,345"), 12345)
        self.assertEqual(parse_gold("1.2万"), 12000)
        self.assertEqual(parse_gold("1.2w"), 12000)
        self.assertEqual(parse_gold("12.3k"), 12300)
        self.assertIsNone(parse_gold("--"))
        self.assertIsNone(parse_gold(""))

    def test_kda(self):
        self.assertEqual(parse_kda("3/1/5"), (3, 1, 5))
        self.assertEqual(parse_kda("3 1 5"), (3, 1, 5))
        self.assertIsNone(parse_kda("3/1"))

    def test_level(self):
        self.assertEqual(parse_level("12级"), 12)
        self.assertEqual(parse_level("12"), 12)
        self.assertIsNone(parse_level("无"))


class TestEconomyRank(unittest.TestCase):
    def test_rank_change_needs_two_samples(self):
        a = EconomyAnalyst(key_items=set())
        base = {(s, i): 5000 - i * 500 for s in ("blue",) for i in range(5)}
        one = dict(base); one[("blue", 1)] = 6000     # 蓝方 2 号位反超
        two = dict(base); two[("blue", 1)] = 6100
        self.assertEqual(a.observe(snap(0, base)), [])
        self.assertEqual(a.observe(snap(10, one)), [])
        alerts = a.observe(snap(20, two))
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].level, "important")
        self.assertIn("领先", alerts[0].text)

    def test_small_lead_ignored(self):
        a = EconomyAnalyst(key_items=set())
        base = {(s, i): 5000 - i * 500 for s in ("blue",) for i in range(5)}
        one = dict(base); one[("blue", 1)] = 5300     # 反超但只领先 300
        two = dict(base); two[("blue", 1)] = 5310
        for t, g in ((0, base), (10, one), (20, two), (30, two)):
            self.assertEqual(a.observe(snap(t, g)), [])


class TestEconomySlope(unittest.TestCase):
    def test_slope_anomaly(self):
        a = EconomyAnalyst(key_items=set(), slope_min=200.0, slope_ratio=1.25)
        seq = [(0, 1000), (10, 3000), (20, 6000), (30, 10000), (40, 14500)]
        alerts = []
        for t, g in seq:
            alerts += a.observe(snap(t, {("blue", 0): g}))
        self.assertTrue(any(x.level == "minor" and "增速" in x.text for x in alerts))
        self.assertTrue(any("blue" in x.key or "slope" in x.key for x in alerts))

    def test_steady_growth_ignored(self):
        a = EconomyAnalyst(key_items=set(), slope_min=100.0)
        alerts = []
        for i in range(5):
            alerts += a.observe(snap(i * 10, {("blue", 0): 1000 + i * 100}))
        self.assertEqual(alerts, [])


class TestEconomyItems(unittest.TestCase):
    def test_key_item(self):
        a = EconomyAnalyst(key_items={"不祥征兆"})
        a.observe(snap(0))
        self.assertEqual(a.observe(snap(10, items={("red", 2): ["不祥征兆"]})), [])
        alerts = a.observe(snap(20, items={("red", 2): ["不祥征兆"]}))
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0].level, "important")
        self.assertIn("不祥征兆", alerts[0].text)
        # 确认后写入基线，不再重复提醒
        self.assertEqual(a.observe(snap(30, items={("red", 2): ["不祥征兆"]})), [])

    def test_non_key_item_ignored(self):
        a = EconomyAnalyst(key_items={"不祥征兆"})
        a.observe(snap(0))
        self.assertEqual(a.observe(snap(10, items={("red", 2): ["铁剑"]})), [])
        self.assertEqual(a.observe(snap(20, items={("red", 2): ["铁剑"]})), [])

    def test_first_snapshot_items_are_baseline(self):
        a = EconomyAnalyst(key_items={"不祥征兆"})
        self.assertEqual(a.observe(snap(0, items={("red", 2): ["不祥征兆"]})), [])
        self.assertEqual(a.observe(snap(10, items={("red", 2): ["不祥征兆"]})), [])


class TestBuild(unittest.TestCase):
    def test_marksman_threat(self):
        adv = advise(["后羿", "鲁班七号"])
        self.assertTrue(adv)
        self.assertIn("普攻", adv[0].reason)
        self.assertIn(adv[0].item, {"反伤刺甲", "极寒风暴", "不祥征兆"})

    def test_heal_threat(self):
        adv = advise(["蔡文姬", "扁鹊"], top=2)
        names = {a.item for a in adv}
        self.assertEqual(names, {"制裁之刃", "梦魇之牙"})

    def test_unknown_heroes(self):
        self.assertEqual(advise(["不存在英雄"]), [])

    def test_coverage_and_damage(self):
        counts, known = tag_counts(["后羿", "妲己", "不存在英雄"])
        self.assertEqual(known, 2)
        self.assertEqual(counts.get("物理"), 1)
        self.assertEqual(counts.get("法术"), 1)
        split = damage_split(["后羿", "妲己"])
        self.assertEqual(split, {"physical": 1, "magic": 1})


if __name__ == "__main__":
    unittest.main()
