"""顶部经济条识别（P3 补充）。

对局画面上方中间有一条「双方经济差」，是全局唯一的常驻经济信号：
打开 TAB 面板才有明细，但顶部差值一直可见。这里只读差值，不猜明细。

版式在 data/top_economy_layout.json（整帧归一化），未校准前 fields 为空，
识别器整体关闭；用真实投屏截图标定后再填框。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from recog.loading import _read
from state.economy import parse_gold

DATA = Path(__file__).resolve().parent.parent / "data"


def load_layout(path: str | Path | None = None) -> dict | None:
    p = Path(path) if path else DATA / "top_economy_layout.json"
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


def parse_diff(text: str) -> int | None:
    """支持 +1.2k / -800 / 领先1.2万 / 落后 3000。正数 = 蓝方（我方）领先。"""
    if not text:
        return None
    t = text.strip()
    v = parse_gold(t)
    if v is None:
        return None
    if "-" in t or "落后" in t or "劣势" in t:
        return -v
    return v


@dataclass(frozen=True)
class TopEconomy:
    t: float
    diff: int          # 蓝方 - 红方，正数我方领先
    raw: str


class TopEconomyRecognizer:
    def __init__(self, layout_path: str | Path | None = None,
                 layout: dict | None = None, every: float = 2.0,
                 reader=None):
        self.layout = layout if layout is not None else load_layout(layout_path)
        self.every = float(every)
        self.reader = reader or _read
        self._last = -1e9

    @property
    def enabled(self) -> bool:
        return bool((self.layout or {}).get("fields", {}).get("diff"))

    def process(self, frame: np.ndarray, t: float) -> TopEconomy | None:
        if not self.enabled or t - self._last < self.every:
            return None
        box = self.layout["fields"]["diff"]
        crop = _crop(frame, box)
        if crop is None:
            return None
        self._last = t
        try:
            res = self.reader(crop) or []
        except Exception:
            return None
        raw = " ".join(str(txt) for _, txt, _ in res).strip()
        diff = parse_diff(raw)
        if diff is None:
            return None
        return TopEconomy(t, diff, raw)


def summary(econ: TopEconomy) -> str:
    sign = "+" if econ.diff >= 0 else "-"
    return f"{sign}{abs(econ.diff)}"
