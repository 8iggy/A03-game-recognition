"""小地图点位跟踪。

每个阵营独立做匈牙利匹配，把单帧检测关联成轨迹：
- 新出现的点先是 tentative，连续命中 confirm_hits 次才 confirmed（过滤技能特效的一两帧误检）。
- confirmed 轨迹没匹配上时：
  - 附近有同阵营已匹配的点 → occluded（头像重叠被盖住），位置跟着那个点走；
  - 否则先 coasting（原地保持，容忍检测闪断），超过 coast_time 才 missing。
- 消失时长只累计小地图可见的时间（经济面板打开期间不算）。
- missing 轨迹可以被新检测「认领」，条件是距离在可达范围内（移速 × 消失时长 + 余量）。
- 阵营满员时新确认的点必然是某个消失者，直接认领。

坐标都是小地图归一化坐标 [0,1]。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

import numpy as np
from scipy.optimize import linear_sum_assignment

from recog.minimap import Dot
from state.events import EventStream

# 实测（B 站样本）：英雄在小地图上移动速度中位数约 0.04/s，90 分位约 0.08/s。
# 取一个偏宽的上限，包含加速、河道加速等情况
MAX_SPEED = 0.16
# 检测抖动 + 闪现等位移技能的余量
GATE_BASE = 0.035
# 头像半径约占小地图宽度的 6%（17px / 272px）
ICON_R = 0.0625

# 每个阵营的人数（self 单列，所以友方是 4）
MAX_TRACKS = {"ally": 4, "enemy": 5, "self": 1}

# 自己的点绕过距离门限认领所需的最低得分
SELF_CLAIM_SCORE = 0.45


@dataclass
class Track:
    id: int
    side: str
    x: float
    y: float
    status: str = "tentative"        # tentative / confirmed / occluded / coasting / missing
    hits: int = 1
    misses: int = 0                  # 连续未匹配（仅 tentative 用）
    first_t: float = 0.0
    last_seen_t: float = 0.0         # 最后一次在小地图上看到的时间
    missing_for: float = 0.0         # 未检测到的时长，只累计小地图可见的时间
    score: float = 0.0
    history: list[tuple[float, float, float]] = field(default_factory=list)  # (t, x, y)

    @property
    def visible(self) -> bool:
        return self.status in ("confirmed", "occluded", "coasting")


class Tracker:
    def __init__(self, events: EventStream | None = None,
                 confirm_hits: int = 3, tentative_max_miss: int = 2,
                 coast_time: float = 1.5, drop_missing_after: float = 180.0,
                 history_len: int = 600):
        self.events = events or EventStream()
        self.confirm_hits = confirm_hits
        self.tentative_max_miss = tentative_max_miss
        self.coast_time = coast_time
        self.drop_missing_after = drop_missing_after
        self.history_len = history_len
        self.tracks: list[Track] = []
        self._ids = count(1)
        self._last_t: float | None = None

    # ------------------------------------------------------------------
    def update(self, t: float, dots: list[Dot], minimap_visible: bool) -> list[Track]:
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        if not minimap_visible:
            # 面板打开/画面切走：什么都不更新，时间也不计入消失时长
            return self.tracks
        # 采集卡顿时 dt 可能很大，限制一下，避免门限放得过宽
        dt = min(dt, 1.0)
        for side in MAX_TRACKS:
            self._update_side(t, dt, side, [d for d in dots if d.side == side])
        self.tracks = [tr for tr in self.tracks
                       if not (tr.status == "missing" and tr.missing_for > self.drop_missing_after)]
        return self.tracks

    def by_side(self, side: str) -> list[Track]:
        return [tr for tr in self.tracks if tr.side == side and tr.status != "tentative"]

    # ------------------------------------------------------------------
    def _update_side(self, t: float, dt: float, side: str, dets: list[Dot]) -> None:
        mine = [tr for tr in self.tracks if tr.side == side]
        for tr in mine:
            if tr.status in ("coasting", "missing"):
                tr.missing_for += dt
        free = list(range(len(dets)))
        matched: set[int] = set()

        def take(pairs, trs, pool):
            for ti, di in pairs:
                tr, d = trs[ti], dets[pool[di]]
                if tr.status == "missing":
                    self._emit_reacquire(t, tr, d)
                self._hit(tr, d, t)
                matched.add(tr.id)
            used = {pool[di] for _, di in pairs}
            return [i for i in pool if i not in used]

        # 1) 在场轨迹按距离门限匹配；coasting 的门限随时长放宽
        live = [tr for tr in mine if tr.status != "missing"]
        if live and free:
            pairs = self._assign(live, [dets[i] for i in free],
                                 lambda tr: GATE_BASE + MAX_SPEED * (dt + tr.missing_for))
            free = take(pairs, live, free)

        # 2) 消失轨迹按可达范围认领
        gone = [tr for tr in mine if tr.status == "missing"]
        if gone and free:
            pairs = self._assign(gone, [dets[i] for i in free],
                                 lambda tr: 2 * GATE_BASE + MAX_SPEED * tr.missing_for)
            free = take(pairs, gone, free)

        # 3) 自己只有一个：任何绿点都归它
        if side == "self" and free and mine and mine[0].status != "tentative":
            tr = mine[0]
            d = max((dets[i] for i in free), key=lambda d: d.score)
            # 绕过距离门限的认领只给高分点：实测远处跳变的误检（塔、地形边缘）得分都 <0.4，
            # 真绿环 90 分位 0.78
            # coasting 只消失了一两秒，跑不出很远，必须走正常距离门限；只有 missing 才允许远距离认领
            if d.score >= SELF_CLAIM_SCORE and tr.status == "missing":
                self._emit_reacquire(t, tr, d)
                self._hit(tr, d, t)
                matched.add(tr.id)
                free = []

        # 4) 没匹配上的轨迹
        pos = [(tr.x, tr.y) for tr in mine if tr.id in matched]
        for tr in mine:
            if tr.id in matched or tr.status == "missing":
                continue
            if tr.status == "tentative":
                tr.misses += 1
                if tr.misses > self.tentative_max_miss:
                    tr.status = "dead"
                continue
            near = [np.hypot(px - tr.x, py - tr.y) for px, py in pos]
            if near and min(near) < ICON_R * 1.3:
                # 被同阵营头像盖住：跟着最近的点走
                tr.x, tr.y = pos[int(np.argmin(near))]
                tr.status = "occluded"
                tr.missing_for = 0.0
                tr.last_seen_t = t
                continue
            if tr.status != "coasting":
                tr.status = "coasting"
                tr.missing_for = dt
            if tr.missing_for >= self.coast_time:
                tr.status = "missing"
                self.events.emit(t, "track_missing", id=tr.id, side=side, xy=(tr.x, tr.y),
                                 last_seen_t=tr.last_seen_t)
        self.tracks = [tr for tr in self.tracks if tr.status != "dead"]

        # 5) 剩余检测开 tentative 轨迹
        n_tent = sum(1 for tr in self.tracks if tr.side == side and tr.status == "tentative")
        for i in sorted(free, key=lambda i: -dets[i].score):
            if n_tent >= 3:
                break
            d = dets[i]
            self.tracks.append(Track(next(self._ids), side, d.x, d.y, first_t=t,
                                     last_seen_t=t, score=d.score, history=[(t, d.x, d.y)]))
            n_tent += 1

        # 6) tentative 转正
        for tr in [tr for tr in self.tracks if tr.side == side and tr.status == "tentative"
                   and tr.hits >= self.confirm_hits]:
            self._promote(t, tr, MAX_TRACKS[side])
        self.tracks = [tr for tr in self.tracks if tr.status != "dead"]

    def _promote(self, t: float, tr: Track, cap: int) -> None:
        side = tr.side
        others = [o for o in self.tracks if o.side == side and o is not tr
                  and o.status not in ("tentative", "dead")]
        if len(others) < cap:
            tr.status = "confirmed"
            self.events.emit(t, "track_confirmed", id=tr.id, side=side, xy=(tr.x, tr.y))
            return
        if side == "self" and tr.score < SELF_CLAIM_SCORE:
            # 自己只有一个，低分的远点（塔、地形边缘）不能靠连续命中就把轨迹拉走
            tr.status = "dead"
            return
        # 满员：新出现的点必然是某个没在场的人。
        # 没有身份信息前按距离最近的认领（P1 加头像识别后替换）
        gone = sorted([o for o in others if o.status in ("missing", "coasting")],
                      key=lambda o: np.hypot(o.x - tr.x, o.y - tr.y))
        dup = [o for o in others if o.status == "occluded"]
        if gone:
            g = gone[0]
            self.events.emit(t, "track_reacquired", id=g.id, side=side,
                             missing_for=round(g.missing_for, 1), from_xy=(g.x, g.y),
                             to_xy=(tr.x, tr.y), forced=True)
            g.x, g.y, g.status, g.missing_for, g.last_seen_t = tr.x, tr.y, "confirmed", 0.0, t
            g.history.extend(tr.history)
            tr.status = "dead"
        elif dup:
            # occluded 轨迹是在跟着别人的点走，可能是重复轨迹，让位给新点
            dup[0].x, dup[0].y, dup[0].status, dup[0].last_seen_t = tr.x, tr.y, "confirmed", t
            tr.status = "dead"
        else:
            tr.status = "dead"   # 满员且都在场，多出来的是误检

    def _emit_reacquire(self, t: float, tr: Track, d: Dot) -> None:
        self.events.emit(t, "track_reacquired", id=tr.id, side=tr.side,
                         missing_for=round(tr.missing_for, 1),
                         from_xy=(tr.x, tr.y), to_xy=(d.x, d.y))

    def _assign(self, tracks: list[Track], dets: list[Dot], gate_fn) -> list[tuple[int, int]]:
        cost = np.array([[np.hypot(tr.x - d.x, tr.y - d.y) for d in dets] for tr in tracks])
        gates = np.array([gate_fn(tr) for tr in tracks])[:, None]
        big = 1e6
        c = np.where(cost <= gates, cost, big)
        rows, cols = linear_sum_assignment(c)
        return [(r, c_) for r, c_ in zip(rows, cols) if c[r, c_] < big]

    def _hit(self, tr: Track, d: Dot, t: float) -> None:
        # 轻度平滑压检测抖动；刚重获时直接跳到新位置
        a = 0.6 if tr.status in ("confirmed", "occluded", "tentative") else 1.0
        tr.x = a * d.x + (1 - a) * tr.x
        tr.y = a * d.y + (1 - a) * tr.y
        tr.score = d.score
        tr.hits += 1
        tr.misses = 0
        tr.missing_for = 0.0
        tr.last_seen_t = t
        tr.history.append((t, tr.x, tr.y))
        if len(tr.history) > self.history_len:
            del tr.history[: len(tr.history) - self.history_len]
        if tr.status != "tentative":
            tr.status = "confirmed"
