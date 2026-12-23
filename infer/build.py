"""针对性出装（推断层）。

输入敌方英雄名，按 data/hero_tags.json 聚合标签，再从 data/items.json 里
挑 vs 标签命中最多的装备。输出是带条件的建议，不是指令。

标签和装备都未实测校准，只做方向性提示；命中英雄覆盖率会随结果返回。
"""
from __future__ import annotations

from dataclasses import dataclass

# 这些标签代表主要威胁来源，权重更高
_HEAVY = {"普攻", "持续输出", "爆发", "回复"}


@dataclass(frozen=True)
class BuildAdvice:
    item: str
    score: float
    reason: str

    @property
    def text(self) -> str:
        return f"{self.item}（{self.reason}）"


def _load(name: str, version: str | None = None) -> dict:
    from state.datasets import load
    return load(name, version=version).data


def tag_counts(heroes: list[str], tags: dict[str, list[str]] | None = None
               ) -> tuple[dict[str, int], int]:
    """返回 (标签计数, 命中标签的英雄数)。未收录的英雄不贡献标签。"""
    tags = tags if tags is not None else _load("hero_tags.json")["tags"]
    counts: dict[str, int] = {}
    known = 0
    for h in heroes:
        ts = tags.get(h)
        if not ts:
            continue
        known += 1
        for t in ts:
            counts[t] = counts.get(t, 0) + 1
    return counts, known


def damage_split(heroes: list[str]) -> dict[str, int]:
    counts, _ = tag_counts(heroes)
    return {"physical": counts.get("物理", 0), "magic": counts.get("法术", 0)}


def advise(enemy_heroes: list[str], top: int = 2) -> list[BuildAdvice]:
    counts, _ = tag_counts(enemy_heroes)
    if not counts:
        return []
    items = _load("items.json")["items"]
    out: list[BuildAdvice] = []
    for it in items:
        hits = [(t, counts[t]) for t in it.get("vs", []) if counts.get(t, 0) > 0]
        if not hits:
            continue
        score = sum(n * (1.5 if t in _HEAVY else 1.0) for t, n in hits)
        hits.sort(key=lambda kv: (-kv[1], kv[0]))
        reason = "对面 " + "、".join(f"{t}×{n}" for t, n in hits)
        out.append(BuildAdvice(it["name"], round(score, 2), reason))
    out.sort(key=lambda a: (-a.score, a.item))
    return out[:top]


def advice_text(advices: list[BuildAdvice]) -> str:
    return "；".join(a.text for a in advices)
