"""经济面板快照（状态层）。

结构按 CLAUDE.md 约定：
    Snapshot(t, players=[{side, slot, role, gold, level, kda, items[], lane}])

解析函数只做纯字符串处理，方便单测；识别层负责把 OCR 结果填进来。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class PlayerSnapshot:
    side: str                       # blue / red
    slot: int                       # 0..4
    role: str = ""
    gold: int = 0
    level: int = 0
    kda: tuple[int, int, int] = (0, 0, 0)
    items: list[str] = field(default_factory=list)
    lane: str = ""

    @property
    def label(self) -> str:
        name = self.role or f"{self.slot + 1}号位"
        return f"{'蓝' if self.side == 'blue' else '红'}方{name}"


@dataclass
class Snapshot:
    t: float
    players: list[PlayerSnapshot] = field(default_factory=list)

    def side(self, side: str) -> list[PlayerSnapshot]:
        return [p for p in self.players if p.side == side]

    def by_slot(self, side: str, slot: int) -> PlayerSnapshot | None:
        for p in self.players:
            if p.side == side and p.slot == slot:
                return p
        return None


_NUM = re.compile(r"(\d+(?:\.\d+)?)")


def parse_gold(text: str) -> int | None:
    """支持 12345 / 12,345 / 1.2万 / 1.2w / 12.3k。解析不出返回 None。"""
    if not text:
        return None
    t = text.replace(",", "").replace("，", "").strip().lower()
    m = _NUM.search(t)
    if not m:
        return None
    v = float(m.group(1))
    if "万" in t or "w" in t:
        v *= 10000
    elif "k" in t:
        v *= 1000
    return int(round(v))


def parse_kda(text: str) -> tuple[int, int, int] | None:
    if not text:
        return None
    nums = re.findall(r"\d+", text)
    if len(nums) < 3:
        return None
    return int(nums[0]), int(nums[1]), int(nums[2])


def parse_level(text: str) -> int | None:
    if not text:
        return None
    m = re.search(r"(\d+)", text)
    return int(m.group(1)) if m else None
