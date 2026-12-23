"""BP 界面识别（P4）。

版式在 data/bp_layout.json（整帧归一化，未校准）。把各槽位的英雄名文字带拼成
一张竖图，一次 OCR，再按行归回槽位——和加载页识别同一套做法。

识别不出就返回空，不硬编。BP 推断由 infer.draft 负责。
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from infer.draft import DraftState
from recog.loading import _read, load_heroes, resolve_hero

DATA = Path(__file__).resolve().parent.parent / "data"
STRIP_W, STRIP_H, PAD = 240, 40, 8


def load_layout(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DATA / "bp_layout.json"
    return json.loads(p.read_text(encoding="utf-8"))


def slot_band(frame: np.ndarray, slot: dict) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, int(slot["x"] * w))
    y0 = max(0, int(slot["y"] * h))
    x1 = min(w, int((slot["x"] + slot["w"]) * w))
    y1 = min(h, int((slot["y"] + slot["h"]) * h))
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return np.zeros((STRIP_H, STRIP_W, 3), np.uint8)
    return cv2.resize(crop, (STRIP_W, STRIP_H))


def montage(frame: np.ndarray, slots: list[dict]) -> tuple[np.ndarray, list[tuple]]:
    keys, strips = [], []
    for s in slots:
        keys.append((s["side"], s["kind"], int(s["index"])))
        strips.append(slot_band(frame, s))
    img = np.zeros((len(strips) * (STRIP_H + PAD) + PAD, STRIP_W, 3), np.uint8)
    for i, st in enumerate(strips):
        y = PAD + i * (STRIP_H + PAD)
        img[y:y + STRIP_H] = st
    return img, keys


def slot_index(yc: float, n: int) -> int:
    idx = int((yc - PAD) // (STRIP_H + PAD))
    return idx if 0 <= idx < n else -1


def read_slots(frame: np.ndarray, layout: dict | None = None, heroes: list[str] | None = None,
               reader=None) -> dict[tuple, str | None]:
    layout = layout or load_layout()
    heroes = heroes or load_heroes()
    reader = reader or _read
    slots = layout.get("slots", [])
    img, keys = montage(frame, slots)
    out: dict[tuple, str | None] = {}
    for box, text, _conf in reader(img):
        idx = slot_index((box[0][1] + box[2][1]) / 2, len(keys))
        if idx < 0:
            continue
        key = keys[idx]
        h = resolve_hero(text, heroes)
        if h is not None:
            out[key] = h
        else:
            out.setdefault(key, None)
    return out


@dataclass
class BPResult:
    slots: dict[tuple, str | None] = field(default_factory=dict)

    def _of(self, side: str, kind: str) -> list[str]:
        idx = sorted(i for (s, k, i) in self.slots if s == side and k == kind)
        return [self.slots[(side, kind, i)] or "?" for i in idx]

    @property
    def bans(self) -> dict[str, list[str]]:
        return {"blue": self._of("blue", "ban"), "red": self._of("red", "ban")}

    @property
    def picks(self) -> dict[str, list[str]]:
        return {"blue": self._of("blue", "pick"), "red": self._of("red", "pick")}

    def state(self) -> DraftState:
        b, r = self.bans, self.picks
        clean = lambda xs: tuple(x for x in xs if x != "?")
        return DraftState(clean(b["blue"]), clean(b["red"]),
                          clean(r["blue"]), clean(r["red"]))

    @property
    def complete(self) -> bool:
        need = sum(1 for (_, kind, _) in self.slots if kind == "pick")
        return bool(need) and all(v for (_, k, _), v in self.slots.items() if k == "pick")


class DraftRecognizer:
    """后台线程读 BP 画面，多帧按槽位投票，读完 10 个选位或超时后回调。"""

    def __init__(self, layout: dict | None = None, heroes: list[str] | None = None,
                 poll: float = 1.5, deadline: float = 90.0, min_votes: int = 2,
                 on_ready=None):
        self.layout = layout or load_layout()
        self.heroes = heroes or load_heroes()
        self.poll = poll
        self.deadline = deadline
        self.min_votes = min_votes
        self.on_ready = on_ready
        self.result: BPResult | None = None
        self.done = False
        self._votes: dict[tuple, Counter] = defaultdict(Counter)
        self._pending: tuple[np.ndarray, float] | None = None
        self._last = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def offer(self, frame: np.ndarray, t: float) -> None:
        if self.done or self._stop.is_set() or t > self.deadline:
            return
        with self._lock:
            self._pending = (frame, t)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def _work(self) -> None:
        while not self._stop.is_set():
            if self.done:
                self._stop.wait(0.2)
                continue
            with self._lock:
                item, self._pending = self._pending, None
            if item is None or time.monotonic() - self._last < self.poll:
                self._stop.wait(0.1)
                continue
            self._last = time.monotonic()
            frame, t = item
            try:
                slots = read_slots(frame, self.layout, self.heroes)
            except Exception:
                slots = {}
            if not slots:
                if t > self.deadline:
                    self.finish()
                continue
            for k, v in slots.items():
                if v:
                    self._votes[k][v] += 1
            picks = [k for k in self._votes if k[1] == "pick"]
            if picks and all(self._votes[k].most_common(1)
                             and self._votes[k].most_common(1)[0][1] >= self.min_votes
                             for k in picks):
                self.finish()
            elif t > self.deadline:
                self.finish()

    def finish(self) -> None:
        if self.done:
            return
        self.result = BPResult({k: (c.most_common(1)[0][0] if c else None)
                                for k, c in self._votes.items()})
        self.done = True
        if self.on_ready:
            self.on_ready(self.result)
