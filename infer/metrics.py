"""评估指标（P5）。

两类：
- 覆盖率：每帧各阵营有多少条可见轨迹（评估检测/跟踪质量）；
- 事件统计：消失、重获、强制认领的比例和间隔（评估跟踪稳定性）。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CoverageCounter:
    sides: tuple[str, ...] = ("ally", "enemy", "self")
    frames: int = 0
    seen: dict[str, int] = field(default_factory=dict)
    track_frames: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        for s in self.sides:
            self.seen.setdefault(s, 0)
            self.track_frames.setdefault(s, 0)

    def observe(self, tracks) -> None:
        self.frames += 1
        for s in self.sides:
            vis = [t for t in tracks
                   if t.side == s and t.status in ("confirmed", "occluded", "coasting")]
            if vis:
                self.seen[s] += 1
            self.track_frames[s] += len(vis)

    def report(self) -> dict[str, dict[str, float]]:
        if not self.frames:
            return {s: {"frame_ratio": 0.0, "avg_tracks": 0.0} for s in self.sides}
        return {s: {"frame_ratio": self.seen[s] / self.frames,
                    "avg_tracks": self.track_frames[s] / self.frames}
                for s in self.sides}


def _get(e, name, default=None):
    if isinstance(e, dict):
        return e.get(name, default)
    return getattr(e, name, default)


def event_metrics(events) -> dict[str, float]:
    missing = [e for e in events if _get(e, "kind") == "track_missing"]
    reacq = [e for e in events if _get(e, "kind") == "track_reacquired"]
    forced = 0
    gaps: list[float] = []
    for e in reacq:
        data = _get(e, "data") or {}
        if data.get("forced"):
            forced += 1
        g = data.get("missing_for")
        if isinstance(g, (int, float)):
            gaps.append(float(g))
    return {
        "missing": len(missing),
        "reacquired": len(reacq),
        "forced": forced,
        "reacquire_rate": len(reacq) / max(1, len(missing)),
        "mean_missing_for": (sum(gaps) / len(gaps)) if gaps else 0.0,
        "max_missing_for": max(gaps) if gaps else 0.0,
    }
