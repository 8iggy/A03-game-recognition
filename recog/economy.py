"""经济面板检测与快照读取（P3）。

检测：优先用表头模板匹配；没有模板时退回「画面中央明显变暗」的启发式。
连续 confirm_frames 帧确认才算打开，小地图可见时一律视为关闭。

读取：按 data/economy_layout.json 里的字段框逐格 OCR。版式未校准，必须用真实
投屏截图调；读到的玩家少于 min_players 就丢弃，避免半截数据触发提醒。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from recog.loading import _read
from state.economy import PlayerSnapshot, Snapshot, parse_gold, parse_kda, parse_level

DATA = Path(__file__).resolve().parent.parent / "data"
ASSETS = Path(__file__).resolve().parent.parent / "assets" / "templates"


def load_layout(path: str | Path | None = None) -> dict | None:
    p = Path(path) if path else DATA / "economy_layout.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _crop(frame: np.ndarray, box: list[float]) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x0 = max(0, int(box[0] * w))
    y0 = max(0, int(box[1] * h))
    x1 = min(w, int((box[0] + box[2]) * w))
    y1 = min(h, int((box[1] + box[3]) * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return frame[y0:y1, x0:x1]


def _text_of(frame: np.ndarray, box: list[float] | None, reader) -> str:
    if not box:
        return ""
    crop = _crop(frame, box)
    if crop is None:
        return ""
    try:
        res = reader(crop) or []
    except Exception:
        return ""
    return " ".join(str(t) for _, t, _ in res).strip()


def read_snapshot(frame: np.ndarray, t: float, layout: dict,
                  reader=None, min_players: int = 6) -> Snapshot | None:
    layout = layout or {}
    rows = layout.get("rows") or []
    if not rows:
        return None
    reader = reader or _read
    players: list[PlayerSnapshot] = []
    for row in rows:
        gold = parse_gold(_text_of(frame, row.get("gold"), reader))
        if gold is None:
            continue
        kda = parse_kda(_text_of(frame, row.get("kda"), reader)) or (0, 0, 0)
        level = parse_level(_text_of(frame, row.get("level"), reader)) or 0
        players.append(PlayerSnapshot(
            side=row.get("side", "blue"), slot=int(row.get("slot", 0)),
            role=row.get("role", ""), gold=gold, level=level, kda=kda,
            lane=row.get("lane", "")))
    if len(players) < min_players:
        return None
    return Snapshot(t, players)


@dataclass
class PanelDetector:
    header_path: str | Path | None = None
    dark_threshold: float = 0.74

    def __post_init__(self):
        self.header = None
        p = Path(self.header_path) if self.header_path else ASSETS / "economy_header.png"
        if p.exists():
            img = cv2.imread(str(p))
            if img is not None:
                self.header = img

    def score(self, frame: np.ndarray) -> float:
        if self.header is not None:
            h, w = frame.shape[:2]
            th, tw = self.header.shape[:2]
            if th <= h and tw <= w:
                r = cv2.matchTemplate(frame, self.header, cv2.TM_CCOEFF_NORMED)
                r[~np.isfinite(r)] = 0
                return float(r.max())
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        center = gray[int(0.15 * h):int(0.85 * h), int(0.15 * w):int(0.85 * w)]
        return float(1.0 - (center.mean() / 255.0)) if center.size else 0.0

    def is_open(self, frame: np.ndarray) -> bool:
        return self.score(frame) >= self.dark_threshold


class EconomyRecognizer:
    def __init__(self, layout_path: str | Path | None = None,
                 layout: dict | None = None,
                 detector: PanelDetector | None = None,
                 confirm_frames: int = 3, read_every: float = 1.5,
                 min_players: int = 6, reader=None):
        self.layout = layout if layout is not None else load_layout(layout_path)
        self.detector = detector or PanelDetector()
        self.confirm_frames = int(confirm_frames)
        self.read_every = float(read_every)
        self.min_players = int(min_players)
        self.reader = reader
        self.opened = False
        self._streak = 0
        self._last_read = -1e9

    @property
    def enabled(self) -> bool:
        return self.layout is not None

    def process(self, frame: np.ndarray, t: float, minimap_visible: bool) -> Snapshot | None:
        if not self.enabled:
            return None
        if minimap_visible:
            self._streak = 0
            self.opened = False
            return None
        score = self.detector.score(frame)
        if score >= self.detector.dark_threshold:
            self._streak += 1
        else:
            self._streak = 0
            if score < self.detector.dark_threshold * 0.8:
                self.opened = False
            return None
        if self._streak < self.confirm_frames:
            return None
        first = not self.opened
        self.opened = True
        if not first and t - self._last_read < self.read_every:
            return None
        self._last_read = t
        return read_snapshot(frame, t, self.layout, self.reader, self.min_players)
