"""P3/P4 识别层：经济面板检测与读取、BP 槽位识别。"""
from __future__ import annotations

import unittest

import numpy as np

from recog.bp import PAD, STRIP_H, BPResult, read_slots, slot_band
from recog.economy import EconomyRecognizer, PanelDetector, read_snapshot


def fill(frame, box, v):
    h, w = frame.shape[:2]
    x0, y0 = int(box[0] * w), int(box[1] * h)
    x1, y1 = int((box[0] + box[2]) * w), int((box[1] + box[3]) * h)
    frame[y0:y1, x0:x1] = v


class TestBP(unittest.TestCase):
    def setUp(self):
        self.layout = {"slots": [
            {"side": "blue", "kind": "ban", "index": 0, "x": 0.0, "y": 0.0, "w": 0.5, "h": 0.5},
            {"side": "red", "kind": "pick", "index": 0, "x": 0.5, "y": 0.5, "w": 0.5, "h": 0.5},
        ]}
        self.frame = np.zeros((100, 100, 3), np.uint8)
        self.frame[0:50, 0:50] = 255

    def test_slot_band_geometry(self):
        self.assertGreater(float(slot_band(self.frame, self.layout["slots"][0]).mean()), 200)
        self.assertLess(float(slot_band(self.frame, self.layout["slots"][1]).mean()), 10)

    def test_read_slots_mapping(self):
        def reader(img):
            yc = PAD + STRIP_H / 2
            return [([(0, yc), (10, yc), (10, yc + 5), (0, yc + 5)], "关羽", 0.9)]

        out = read_slots(self.frame, self.layout, heroes=["关羽"], reader=reader)
        self.assertEqual(out[("blue", "ban", 0)], "关羽")
        self.assertNotIn(("red", "pick", 0), out)

    def test_read_slots_ignores_out_of_range(self):
        def reader(img):
            return [([(0, 1000), (10, 1000), (10, 1010), (0, 1010)], "关羽", 0.9)]

        self.assertEqual(read_slots(self.frame, self.layout, heroes=["关羽"], reader=reader), {})

    def test_result_state(self):
        r = BPResult({
            ("blue", "pick", 0): "关羽",
            ("blue", "pick", 1): None,
            ("red", "pick", 0): "马超",
            ("blue", "ban", 0): "妲己",
        })
        self.assertEqual(r.picks["blue"], ["关羽", "?"])
        self.assertEqual(r.bans["blue"], ["妲己"])
        st = r.state()
        self.assertEqual(st.blue_picks, ("关羽",))
        self.assertEqual(st.red_picks, ("马超",))
        self.assertFalse(r.complete)


class TestEconomy(unittest.TestCase):
    def setUp(self):
        self.layout = {"rows": [
            {"side": "blue", "slot": 0,
             "gold": [0.02, 0.02, 0.10, 0.10], "kda": [0.02, 0.14, 0.10, 0.10],
             "level": [0.02, 0.26, 0.10, 0.10]},
            {"side": "red", "slot": 0,
             "gold": [0.02, 0.50, 0.10, 0.10], "kda": [0.02, 0.62, 0.10, 0.10],
             "level": [0.02, 0.74, 0.10, 0.10]},
        ]}
        self.frame = np.zeros((100, 100, 3), np.uint8)
        for row in self.layout["rows"]:
            fill(self.frame, row["gold"], 200)
            fill(self.frame, row["kda"], 120)
            fill(self.frame, row["level"], 60)

    @staticmethod
    def reader(crop):
        m = float(crop.mean())
        text = "12345" if m > 180 else ("3/1/5" if m > 100 else "15")
        return [([(0, 0), (9, 0), (9, 9), (0, 9)], text, 0.9)]

    def test_panel_score(self):
        det = PanelDetector(header_path="不存在.png")
        bright = np.full((100, 100, 3), 220, np.uint8)
        dark = np.full((100, 100, 3), 20, np.uint8)
        self.assertGreater(det.score(dark), det.score(bright))
        self.assertGreater(det.score(dark), 0.8)

    def test_read_snapshot(self):
        snap = read_snapshot(self.frame, 5.0, self.layout, self.reader, min_players=2)
        self.assertIsNotNone(snap)
        self.assertEqual(len(snap.players), 2)
        p = snap.by_slot("blue", 0)
        self.assertEqual(p.gold, 12345)
        self.assertEqual(p.kda, (3, 1, 5))
        self.assertEqual(p.level, 15)

    def test_min_players(self):
        self.assertIsNone(read_snapshot(self.frame, 5.0, self.layout, self.reader, min_players=3))

    def test_confirm_frames_and_minimap_reset(self):
        class FakeDetector:
            dark_threshold = 0.5

            def score(self, frame):
                return 0.9

        rec = EconomyRecognizer(layout=self.layout, detector=FakeDetector(),
                                confirm_frames=3, reader=self.reader, min_players=2)
        self.assertIsNone(rec.process(self.frame, 0.0, False))
        self.assertIsNone(rec.process(self.frame, 1.0, False))
        snap = rec.process(self.frame, 2.0, False)
        self.assertIsNotNone(snap)
        self.assertTrue(rec.opened)

        self.assertIsNone(rec.process(self.frame, 3.0, True))
        self.assertFalse(rec.opened)
        self.assertIsNone(rec.process(self.frame, 4.0, False))
        self.assertIsNone(rec.process(self.frame, 5.0, False))
        self.assertIsNotNone(rec.process(self.frame, 6.0, False))


if __name__ == "__main__":
    unittest.main()
