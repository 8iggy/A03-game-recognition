"""P4：阵容结构 / BP 贝叶斯推断。"""
from __future__ import annotations

import unittest

from infer.composition import analyze, detail as comp_detail, summary as comp_summary
from infer.draft import (Branch, DraftExpert, DraftState, matchup_text,
                         summary as draft_summary)

TAGS = {
    "A": ["控制"],
    "B": ["位移"],
    "C": ["前排"],
    "D": ["爆发"],
    "E": ["前排", "控制"],
}
RULES = [
    {"attacker": "控制", "victim": "位移", "weight": 0.9},
    {"attacker": "爆发", "victim": "前排", "weight": 0.5},
]


def expert(priors=None, tags=None, rules=None, pairs=None):
    priors = priors if priors is not None else {
        "bans": {"A": 0.6, "D": 0.2, "E": 0.1},
        "picks": {"B": 0.5, "C": 0.5},
    }
    return DraftExpert(priors=priors, tags=tags or TAGS,
                       counters={"tag_rules": rules or RULES, "hero_pairs": pairs or {}})


class TestComposition(unittest.TestCase):
    def test_team_structure(self):
        r = analyze(["张飞", "牛魔", "后羿", "妲己", "韩信"])
        self.assertEqual(r.known, 5)
        self.assertEqual(r.counts.get("前排"), 2)
        self.assertEqual(r.style, "强开团")
        self.assertEqual(r.phase, "中期")
        self.assertTrue(any("前排厚度" in s for s in r.win_conditions))
        self.assertTrue(any("缺少回复" in s for s in r.risks))
        self.assertIn("位移少，怕强开和突进", r.risks)

    def test_marksman_only_risk(self):
        r = analyze(["后羿", "鲁班七号"])
        self.assertEqual(r.damage, {"physical": 2, "magic": 0})
        self.assertIn("没有稳定前排", r.risks)
        self.assertIn("控制不足，怕对方强开", r.risks)
        self.assertFalse(r.signal_ok)

    def test_unknown_and_empty(self):
        self.assertEqual(analyze(["不存在英雄"]).known, 0)
        self.assertIn("信号不足", comp_summary(analyze([])))

    def test_summary(self):
        s = comp_summary(analyze(["张飞", "牛魔", "后羿", "妲己", "韩信"]))
        self.assertIn("强开团", s)

    def test_detail_win_risk(self):
        d = comp_detail(analyze(["张飞", "牛魔", "后羿", "妲己", "韩信"]))
        self.assertIn("胜负手", d)
        self.assertIn("风险", d)
        self.assertEqual(comp_detail(analyze([])), "")   # 信号不足不硬编


class TestDraftInference(unittest.TestCase):
    def test_ban_points_to_countered_target(self):
        e = expert()
        inf = e.infer_pick(DraftState(red_bans=("A",)), "red")
        self.assertTrue(inf.ok)
        top = inf.branches[0]
        self.assertEqual(top.hero, "B")        # A 禁的是位移位 B 的克星
        self.assertGreater(top.prob, 0.8)
        self.assertGreater(top.prob, inf.branches[1].prob)

    def test_no_priors_is_signal_insufficient(self):
        e = expert(priors={"bans": {}, "picks": {}})
        inf = e.infer_pick(DraftState(), "red")
        self.assertFalse(inf.ok)
        self.assertIn("信号不足", inf.note)

    def test_priors_without_ban_rates_still_works(self):
        e = expert(priors={"bans": {}, "picks": {"B": 0.7, "C": 0.3}})
        inf = e.infer_pick(DraftState(), "red")
        self.assertTrue(inf.ok)
        self.assertEqual(inf.branches[0].hero, "B")
        self.assertIn("禁位数据不足", inf.note)

    def test_banned_heroes_excluded(self):
        e = expert()
        inf = e.infer_pick(DraftState(red_picks=("B",), red_bans=("A",)), "red")
        self.assertTrue(inf.ok)
        self.assertNotIn("B", [b.hero for b in inf.branches])

    def test_hero_pair_counter(self):
        e = expert(pairs={"D>B": 0.8})
        self.assertAlmostEqual(e.strength("D", "B"), 0.8)
        self.assertAlmostEqual(e.strength("A", "B"), 0.9)

    def test_suggest_bans_prefers_high_info_counter(self):
        e = expert()
        inf = e.suggest_bans(DraftState(blue_picks=("B",)), "blue")
        self.assertTrue(inf.ok)
        self.assertEqual(inf.branches[0].hero, "E")   # 低 ban 率 + 同样克制，信息量更高
        self.assertIn("克制 B", inf.branches[0].reason)
        self.assertIsInstance(inf.branches[0], type(inf.branches[0]))

    def test_suggest_bans_signal_insufficient(self):
        e = expert(priors={"bans": {}, "picks": {}})
        inf = e.suggest_bans(DraftState(blue_picks=("B",)), "blue")
        self.assertFalse(inf.ok)
        self.assertIn("信号不足", inf.note)

    def test_matchups_are_enemy_counters(self):
        e = expert()
        pairs = e.matchups(DraftState(blue_picks=("B",), red_picks=("A",)), "blue")
        self.assertEqual(pairs[0][0], "A")
        self.assertEqual(pairs[0][1], "B")
        self.assertAlmostEqual(pairs[0][2], 0.9)
        self.assertEqual(matchup_text(pairs), "A克B 90%")
        # 过滤强度不足的对位；空阵容返回空串
        self.assertEqual(e.matchups(DraftState(blue_picks=("C",), red_picks=("B",)), "blue"), [])
        self.assertEqual(matchup_text([]), "")

    def test_summary_with_responses(self):
        e = expert()
        inf = e.infer_pick(DraftState(red_bans=("A",)), "red")
        self.assertEqual(inf.branches[0].hero, "B")
        text = draft_summary(inf, with_responses=True)
        self.assertIn("应答", text)
        self.assertNotIn("应答", draft_summary(inf))


if __name__ == "__main__":
    unittest.main()
