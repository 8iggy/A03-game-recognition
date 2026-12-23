"""经济面板提醒（推断层）。

触发条件（任一，按 CLAUDE.md）：
- 经济排名变化，且领先超过 800 金；
- 最近 3 次采样经济斜率异常；
- 出现关键装备。

防抖：同一 key 20 秒内不重复提醒；所有提醒都要连续两次采样一致才确认。
只陈述事实，不给指令。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from state.economy import PlayerSnapshot, Snapshot

DATA = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class Alert:
    t: float
    key: str
    level: str          # important / minor
    text: str


def load_item_names(path: str | Path | None = None) -> set[str]:
    p = Path(path) if path else DATA / "items.json"
    cfg = json.loads(p.read_text(encoding="utf-8"))
    return {it["name"] for it in cfg.get("items", [])}


class EconomyAnalyst:
    def __init__(self, lead: int = 800, debounce: float = 20.0,
                 slope_min: float = 200.0, slope_ratio: float = 1.25,
                 key_items: set[str] | None = None, max_history: int = 8):
        self.lead = int(lead)
        self.debounce = float(debounce)
        self.slope_min = float(slope_min)
        self.slope_ratio = float(slope_ratio)
        self.key_items = key_items if key_items is not None else load_item_names()
        self.max_history = max_history
        self.history: list[Snapshot] = []
        self._last_emit: dict[str, float] = {}
        self._pending: dict[str, int] = {}
        self._items: dict[tuple[str, int], set[str]] = {}
        self._rank_ref: dict[tuple[str, int], int] = {}

    # ------------------------------------------------------------------
    def observe(self, snap: Snapshot) -> list[Alert]:
        cands: list[tuple[str, str, str]] = []
        cands += self._rank_changes(snap)
        cands += self._slopes(snap)
        cands += self._items_seen(snap)
        self.history.append(snap)
        if len(self.history) > self.max_history:
            del self.history[: len(self.history) - self.max_history]

        seen: set[str] = set()
        out: list[Alert] = []
        for key, level, text in cands:
            seen.add(key)
            n = self._pending.get(key, 0) + 1
            self._pending[key] = n
            if n < 2:
                continue
            last = self._last_emit.get(key)
            if last is not None and snap.t - last < self.debounce:
                continue
            self._last_emit[key] = snap.t
            self._pending.pop(key, None)
            self._commit(key)
            out.append(Alert(snap.t, key, level, text))
        for k in list(self._pending):
            if k not in seen:
                self._pending.pop(k, None)
        return out

    # ------------------------------------------------------------------
    def _rank_changes(self, cur: Snapshot) -> list[tuple[str, str, str]]:
        """与每个玩家此前的最高排名比。排名变化要持续到下一次采样才算确认，
        所以参考系不能取上一帧，否则第二帧就「没变化」了。"""
        out = []
        for side in ("blue", "red"):
            new = sorted(cur.side(side), key=lambda p: -p.gold)
            known = any(k[0] == side for k in self._rank_ref)
            if not known:
                for i, p in enumerate(new):
                    self._rank_ref[(side, p.slot)] = i
                continue
            for i, p in enumerate(new):
                before = self._rank_ref.get((side, p.slot))
                if before is None:
                    self._rank_ref[(side, p.slot)] = i
                    continue
                if i >= before:
                    continue
                gap = p.gold - (new[i + 1].gold if i + 1 < len(new) else 0)
                if gap < self.lead:
                    continue
                out.append((
                    f"rank:{side}:{p.slot}:{i}",
                    "important",
                    f"{p.label} 经济升到第{i + 1}，领先下一名 {gap}",
                ))
        return out

    def _slopes(self, cur: Snapshot) -> list[tuple[str, str, str]]:
        if len(self.history) < 3:
            return []
        out = []
        # 每个玩家取最近 4 个采样点算斜率
        snaps = self.history[-4:] + [cur]
        for side in ("blue", "red"):
            for slot in range(5):
                xs: list[tuple[float, int]] = []
                for s in snaps:
                    p = s.by_slot(side, slot)
                    if p is not None:
                        xs.append((s.t, p.gold))
                if len(xs) < 3:
                    continue
                slopes = []
                for (t0, g0), (t1, g1) in zip(xs, xs[1:]):
                    dt = t1 - t0
                    if dt > 0:
                        slopes.append((g1 - g0) / dt)
                if len(slopes) < 2:
                    continue
                latest, base = slopes[-1], slopes[:-1]
                mean = sum(base) / len(base)
                if latest < self.slope_min:
                    continue
                if latest < max(self.slope_min, self.slope_ratio * max(mean, 1.0)):
                    continue
                label = PlayerSnapshot(side, slot).label
                out.append((f"slope:{side}:{slot}", "minor",
                            f"{label} 经济增速异常：{latest:.0f}/秒（此前均值 {mean:.0f}）"))
        return out

    def _items_seen(self, cur: Snapshot) -> list[tuple[str, str, str]]:
        out = []
        for p in cur.players:
            k = (p.side, p.slot)
            if k not in self._items:
                # 第一次看到该玩家：把已有装备当基线，不逐件提醒
                self._items[k] = set(p.items)
                continue
            baseline = self._items[k]
            new = [it for it in p.items if it in self.key_items and it not in baseline]
            for it in new:
                # 候选在确认前会持续出现；确认后由 _commit 写进基线
                out.append((f"item:{p.side}:{p.slot}:{it}", "important",
                            f"{p.label} 出了关键装备 {it}"))
        return out

    def _commit(self, key: str) -> None:
        """提醒确认后更新参考状态，避免同一条事实反复触发。"""
        parts = key.split(":")
        if len(parts) == 4 and parts[0] == "item":
            side, slot, item = parts[1], int(parts[2]), parts[3]
            self._items.setdefault((side, slot), set()).add(item)
        elif len(parts) == 4 and parts[0] == "rank":
            side, slot, rank = parts[1], int(parts[2]), int(parts[3])
            self._rank_ref[(side, slot)] = rank
