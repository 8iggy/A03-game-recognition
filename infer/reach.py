"""消失英雄的可达热力图（推断层）。

不做逐像素地形：用几何先验。坐标是小地图归一化 [0,1]，蓝方基地在左下 (0,1)，红方基地在右上 (1,0)。
- 三档：沿两基地连线的投影 s，s<0.42 蓝区，0.42-0.58 河道，其余红区。
- 可达：以最后位置为圆心、半径 = 移速 x 消失时长的软边圆盘。
- 先验：三路和野区略高于边角空地；消失 >= RECALL_T 秒后，逐渐累积「已回城」的基地概率。
只输出概率和区域名，信号弱时（消失太久、分布太平）返回 None，不硬编。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N = 48
REACH_SPEED = 0.08          # 典型移速（小地图宽度/秒），和 ui/overlay.py 一致
RECALL_T = 8.0              # 回城读条加落地约 8 秒
BASE = {"blue": (0.07, 0.93), "red": (0.93, 0.07)}

_gy, _gx = np.mgrid[0:N, 0:N]
GX = (_gx + 0.5) / N
GY = (_gy + 0.5) / N
_S = (GX + (1 - GY)) / 2    # 0 = 蓝基地，1 = 红基地


def tier(x: float, y: float) -> str:
    s = (x + (1 - y)) / 2
    return "蓝区" if s < 0.42 else ("红区" if s > 0.58 else "河道")


def quadrant(x: float, y: float) -> str:
    """粗分块。蓝基地在左下 (0,1)，红基地在右上 (1,0)：
    中路沿两基地连线（x-y 偏离基地线 y=1-x 的距离小）；
    上路在左上角一带（x、y 都小），下路在右下角一带（x、y 都大）；
    其余是左下 / 右上的野区（靠蓝 / 靠红）。基地附近单列。"""
    if x < 0.17 and y > 0.83:
        return "蓝基地"
    if x > 0.83 and y < 0.17:
        return "红基地"
    if abs(x + y - 1) < 0.09:
        return "中路"
    if x + y < 1 and min(x, y) < 0.2:
        return "上路"
    if x + y > 1 and max(x, y) > 0.8:
        return "下路"
    return "蓝半野区" if x < y else "红半野区"


def _prior() -> np.ndarray:
    p = np.full((N, N), 0.6)
    edge = np.minimum.reduce([GX, GY, 1 - GX, 1 - GY])
    p[edge < 0.14] = 1.0                        # 边路
    p[np.abs(GX + GY - 1) < 0.12] = 1.0         # 中路
    p[np.abs(GX - GY) < 0.08] = 0.8             # 河道
    p[edge < 0.03] = 0.2                        # 贴边外墙
    return p


PRIOR = _prior()


@dataclass
class Heat:
    grid: np.ndarray            # (N,N)，和为 1
    tiers: dict[str, float]     # 三档概率
    top: str                    # 概率最高的区域描述
    top_p: float
    recalled: float             # 「可能已回城」的概率
    excluded: list[str] = None  # 概率 <3% 的区域，基本可排除
    areas: dict[str, float] = None


def heat(x: float, y: float, missing_for: float, side: str = "enemy") -> Heat | None:
    """side=enemy 时回城点是红基地；友方用蓝基地。"""
    t = max(missing_for, 0.0)
    r = max(REACH_SPEED * t, 0.03)
    d = np.hypot(GX - x, GY - y)
    disk = 1.0 / (1.0 + np.exp((d - r) / (0.15 * r + 0.01)))      # 软边圆盘
    # 离圆心越远越不可能走满：叠一个随时长变宽的衰减
    disk = disk * np.exp(-d / (r + 0.12))
    g = disk * PRIOR
    g = g / g.sum()
    recalled = float(np.clip((t - RECALL_T) / 22.0, 0.0, 0.5)) if t >= RECALL_T else 0.0
    field = g                    # 未回城部分，用于区域排序和三档概率
    tiers = {"蓝区": float(field[_S < 0.42].sum()),
             "河道": float(field[(_S >= 0.42) & (_S <= 0.58)].sum()),
             "红区": float(field[_S > 0.58].sum())}
    # 区域概率：按格子的区域名聚合
    agg: dict[str, float] = {}
    for iy in range(0, N, 2):
        for ix in range(0, N, 2):
            k = quadrant(float(GX[iy, ix]), float(GY[iy, ix]))
            agg[k] = agg.get(k, 0.0) + float(field[iy:iy + 2, ix:ix + 2].sum())
    ranked = sorted(agg.items(), key=lambda kv: -kv[1])
    top, top_p = ranked[0]
    second_p = ranked[1][1] if len(ranked) > 1 else 0.0
    # 基地不参与排除：回城不受移速限制，消失一段时间后随时可能已在基地
    excluded = [k for k, v in ranked if v < 0.03 and "基地" not in k]
    if t > 45:
        return None   # 圆盘已盖满全图，没有信息量
    if top_p < 0.25 or top_p - second_p < 0.05:
        top, top_p = "", 0.0   # 不挑最可能区域，只给排除信息
    return Heat(g, tiers, top, top_p, recalled, excluded, dict(ranked))
