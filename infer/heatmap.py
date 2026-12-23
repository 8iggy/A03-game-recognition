"""消失热力图（推断层）。

把多个敌方消失者的可达概率场叠成一张 48x48 网格，给副屏小窗做半透明底图。
单个英雄的场来自 infer.reach.heat；越早消失、信息越具体，权重越高。

只做可视化，不产生新的结论。
"""
from __future__ import annotations

import cv2
import numpy as np

from infer.reach import N, heat


def combine(tracks, side: str = "enemy", min_missing: float = 3.0,
            max_missing: float = 45.0) -> np.ndarray | None:
    """返回 (N,N) 归一化概率场；没有可用的消失者时返回 None。"""
    parts: list[np.ndarray] = []
    weights: list[float] = []
    for tr in tracks:
        if tr.side != side or tr.status != "missing":
            continue
        if not (min_missing <= tr.missing_for <= max_missing):
            continue
        h = heat(tr.x, tr.y, tr.missing_for, side)
        if h is None:
            continue
        w = 1.0 / (1.0 + tr.missing_for / 20.0)
        parts.append(h.grid * w)
        weights.append(w)
    if not parts or not any(weights):
        return None
    g = np.sum(parts, axis=0)
    s = float(g.sum())
    if s <= 0:
        return None
    return g / s


def rgba(grid: np.ndarray, alpha_max: int = 190, gamma: float = 0.7) -> np.ndarray:
    """概率场 → RGBA 图（供 Qt 的 Format_RGBA8888 直接使用）。"""
    p = np.clip(grid, 0.0, None)
    m = float(p.max())
    p = p / m if m > 0 else p
    p = np.power(p, gamma)
    u8 = (p * 255).astype(np.uint8)
    color = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    out = cv2.cvtColor(color, cv2.COLOR_BGR2RGBA)
    out[..., 3] = (p * alpha_max).astype(np.uint8)
    return out


def top_area(grid: np.ndarray, tracks, side: str = "enemy") -> str | None:
    """热力图峰值落在哪个区域名（复用 reach.quadrant 的分块）。"""
    from infer.reach import quadrant
    iy, ix = np.unravel_index(int(np.argmax(grid)), grid.shape)
    x, y = (ix + 0.5) / N, (iy + 0.5) / N
    inside = [t for t in tracks if t.side == side and t.status == "missing"]
    if not inside:
        return None
    return quadrant(x, y)
