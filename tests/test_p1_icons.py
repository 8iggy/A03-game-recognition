"""P1：头像模板匹配与点位绑定。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from recog.hero_icons import (HeroBinder, IconMatcher, allowed_from_roster,
                              crop_icon, load_templates, parse_bind)


def _pattern(kind: str) -> np.ndarray:
    a = np.zeros((32, 32), np.uint8)
    if kind == "h":
        a[:] = np.arange(32, dtype=np.uint8)[None, :] * 8
    elif kind == "v":
        a[:] = np.arange(32, dtype=np.uint8)[:, None] * 8
    elif kind == "checker":
        for y in range(32):
            for x in range(32):
                a[y, x] = 255 if (x // 4 + y // 4) % 2 else 20
    return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)


def _write(path: Path, img: np.ndarray) -> None:
    """cv2.imwrite 在 Windows 上写不了中文文件名，走字节流。"""
    ok, buf = cv2.imencode(".png", img)
    assert ok
    buf.tofile(str(path))


class TestMatcher(unittest.TestCase):
    def test_templates_match_exact(self):
        with tempfile.TemporaryDirectory() as d:
            for name, kind in (("关羽", "h"), ("马超", "v"), ("妲己", "checker")):
                _write(Path(d) / f"{name}.png", _pattern(kind))
            m = IconMatcher(folder=d)
            self.assertEqual(set(m.templates), {"关羽", "马超", "妲己"})
            hit = m.match(_pattern("v"))
            self.assertIsNotNone(hit)
            self.assertEqual(hit[0], "马超")
            self.assertGreater(hit[1], 0.99)

    def test_unknown_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            _write(Path(d) / "关羽.png", _pattern("h"))
            m = IconMatcher(folder=d, min_score=0.55)
            rng = np.random.default_rng(0)
            noise = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
            self.assertIsNone(m.match(noise))

    def test_empty_templates(self):
        m = IconMatcher(templates={})
        self.assertIsNone(m.match(_pattern("h")))

    def test_crop_icon_center(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[35:65, 35:65] = 255
        loc = SimpleNamespace(x=0, y=0, w=100, h=100, scale=1.0)
        crop = crop_icon(frame, loc, 0.5, 0.5)
        self.assertIsNotNone(crop)
        self.assertGreater(float(crop.mean()), 200)


class FakeMatcher:
    def __init__(self, hero="关羽"):
        self.hero = hero
        self.calls = 0

    def match(self, crop):
        self.calls += 1
        return self.hero, 0.9, 0.3


def tr(tid, side="enemy", status="confirmed"):
    return SimpleNamespace(id=tid, side=side, x=0.5, y=0.5, status=status)


class TestBinder(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 100, 3), np.uint8)
        self.loc = SimpleNamespace(x=0, y=0, w=100, h=100, scale=1.0)

    def test_two_votes_bind(self):
        b = HeroBinder(matcher=FakeMatcher("关羽"), min_votes=2)
        b.observe(self.frame, self.loc, [tr(1)])
        names = b.observe(self.frame, self.loc, [tr(1)])
        self.assertEqual(names, {1: "关羽"})

    def test_one_vote_not_enough(self):
        b = HeroBinder(matcher=FakeMatcher("关羽"), min_votes=2)
        self.assertEqual(b.observe(self.frame, self.loc, [tr(1)]), {})

    def test_tentative_ignored(self):
        b = HeroBinder(matcher=FakeMatcher("关羽"), min_votes=1)
        self.assertEqual(b.observe(self.frame, self.loc, [tr(1, status="tentative")]), {})

    def test_roster_filter(self):
        b = HeroBinder(matcher=FakeMatcher("关羽"), min_votes=1)
        names = b.observe(self.frame, self.loc, [tr(1)],
                          allowed={"enemy": {"马超"}})
        self.assertEqual(names, {})

    def test_duplicate_hero_claims_one_track(self):
        b = HeroBinder(matcher=FakeMatcher("关羽"), min_votes=1)
        b.observe(self.frame, self.loc, [tr(1), tr(2)])
        names = b.names_for([tr(1), tr(2)])
        self.assertEqual(len(names), 1)
        self.assertEqual(set(names.values()), {"关羽"})

    def test_manual_override(self):
        b = HeroBinder(matcher=FakeMatcher("关羽"), min_votes=2)
        b.bind_manual({2: "马超"})
        names = b.observe(self.frame, self.loc, [tr(2)])
        self.assertEqual(names, {2: "马超"})

    def test_allowed_from_roster(self):
        a = allowed_from_roster({("blue", 0): "关羽", ("red", 0): "马超", ("red", 1): "?"})
        self.assertIn("关羽", a["ally"])
        self.assertIn("关羽", a["self"])
        self.assertEqual(a["enemy"], {"马超"})
        self.assertIsNone(allowed_from_roster(None))

    def test_parse_bind(self):
        self.assertEqual(parse_bind("enemy#3=韩信,ally#1=关羽"), {3: "韩信", 1: "关羽"})
        with self.assertRaises(ValueError):
            parse_bind("bad")


if __name__ == "__main__":
    unittest.main()
