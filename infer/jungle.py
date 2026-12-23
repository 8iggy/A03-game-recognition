"""野区状态（推断层，事实优先）。

不做野怪计时——只读屏看不到击杀，硬算刷新时间就是编。
这里只统计：敌方每个单位最后一次出现在哪片野区、距今多久。区域矩形在
data/jungle_model.json，未校准，标注 unverified。

输出是事实，不推断「他一定在打野」。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class AreaPing:
    name: str
    last_seen: float | None      # 游戏时间；None = 观察窗口内没出现过
    ago: float | None


@dataclass(frozen=True)
class JungleReport:
    t: float
    areas: list[AreaPing]        # 按最近出现时间排序
    recent: float                # 判定「最近」的窗口（秒）


class JungleWatcher:
    def __init__(self, path: str | Path | None = None, recent: float = 60.0):
        p = Path(path) if path else DATA / "jungle_model.json"
        cfg = json.loads(p.read_text(encoding="utf-8"))
        self.areas = [dict(a) for a in cfg.get("areas", [])]
        self.recent = float(recent)

    def observe(self, t: float, tracks) -> JungleReport:
        pings: list[AreaPing] = []
        floor_t = t - self.recent
        for area in self.areas:
            x0, y0 = float(area["x0"]), float(area["y0"])
            x1, y1 = float(area["x1"]), float(area["y1"])
            last: float | None = None
            for tr in tracks:
                if tr.side != "enemy":
                    continue
                for ht, hx, hy in tr.history:
                    if ht < floor_t or ht > t:
                        continue
                    if x0 <= hx <= x1 and y0 <= hy <= y1 and (last is None or ht > last):
                        last = ht
            pings.append(AreaPing(area["name"], last, None if last is None else round(t - last, 1)))
        pings.sort(key=lambda p: (p.ago is None, p.ago if p.ago is not None else 1e9))
        return JungleReport(t, pings, self.recent)


def summary(report: JungleReport, max_items: int = 2) -> str:
    hot = [p for p in report.areas if p.ago is not None]
    if not hot:
        return f"野区 {report.recent:.0f}s 内无敌方"
    parts = [f"{p.name} {p.ago:.0f}s前" for p in hot[:max_items]]
    return "；".join(parts)
