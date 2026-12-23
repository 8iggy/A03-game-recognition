"""兵线三档推算（推断层）。

只回答「每条线现在大致压到哪」，分 我方半场 / 河道 / 对方半场 三档，不做秒级到达时间。
同一时刻场上可能有两波兵，取仍在场上的最前一波（最早出发且未清完的那波）。

模型参数全部在 data/lane_model.json，未用真实录像校准；改数据即可调整，不用改代码。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

LANES = ("上路", "中路", "下路")
TIERS = ("未出兵", "我方半场", "河道", "对方半场")


@dataclass(frozen=True)
class LaneState:
    lane: str
    tier: str
    age: float          # 该波兵线已出门的秒数（已含分路偏移）
    next_spawn: float   # 下一波出生时间


@dataclass(frozen=True)
class LaneReport:
    t: float
    lanes: dict[str, LaneState]
    next_spawn: float
    pregame: bool = False


class LaneModel:
    def __init__(self, path: str | Path | None = None):
        p = Path(path) if path else DATA / "lane_model.json"
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.first = float(cfg.get("first_spawn", 30.0))
        self.period = max(1.0, float(cfg.get("wave_period", 30.0)))
        self.to_river = float(cfg.get("to_river", 22.0))
        self.to_enemy = float(cfg.get("to_enemy_half", 40.0))
        self.clear = max(self.to_enemy + 1.0, float(cfg.get("clear", 58.0)))
        self.offset = {k: float(v) for k, v in (cfg.get("lane_offset") or {}).items()}

    def _front_age(self, t: float) -> tuple[float, float, int]:
        """返回 (最前一波的年龄, 最新一波出生时间, 最新一波序号)。"""
        k_new = int((t - self.first) // self.period)
        spawn_new = self.first + k_new * self.period
        age_new = t - spawn_new
        # 上一波如果还没清完，它更靠前，以它为准
        if k_new > 0 and age_new + self.period <= self.clear:
            return age_new + self.period, spawn_new, k_new
        return age_new, spawn_new, k_new

    def at(self, t: float) -> LaneReport:
        t = max(0.0, float(t))
        if t < self.first:
            return LaneReport(
                t,
                {lane: LaneState(lane, "未出兵", 0.0, self.first) for lane in LANES},
                self.first,
                True,
            )
        age, spawn_new, _ = self._front_age(t)
        next_spawn = spawn_new + self.period
        lanes: dict[str, LaneState] = {}
        for lane in LANES:
            a = max(0.0, age - self.offset.get(lane, 0.0))
            if a < self.to_river:
                tier = "我方半场"
            elif a < self.to_enemy:
                tier = "河道"
            else:
                tier = "对方半场"
            lanes[lane] = LaneState(lane, tier, round(a, 1), next_spawn)
        return LaneReport(t, lanes, next_spawn)


def summary(report: LaneReport) -> str:
    """一行紧凑描述，给副屏小窗用。"""
    if report.pregame:
        return f"兵线未出（{report.next_spawn:.0f}s）"
    parts = [f"{lane[0]}:{st.tier}" for lane, st in report.lanes.items()]
    return " ".join(parts)
