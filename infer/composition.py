"""阵容结构分析（推断层）。

输出：胜负手、强势期、团战形态、关键风险。
权重顺序按 CLAUDE.md：阵容结构 > 伤害构成 > 对位克制。

只做结构性判断，不做胜率预测。标签覆盖率不足时如实写「信号不足」。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from infer.build import tag_counts


@dataclass(frozen=True)
class CompReport:
    heroes: tuple[str, ...]
    known: int
    total: int
    counts: dict[str, int]
    damage: dict[str, int]
    phase: str
    style: str
    win_conditions: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return self.known / self.total if self.total else 0.0

    @property
    def signal_ok(self) -> bool:
        return self.known >= 3 and self.coverage >= 0.6


def analyze(heroes: list[str]) -> CompReport:
    heroes = [h for h in heroes if h and h != "?"]
    counts, known = tag_counts(heroes)
    total = len(heroes)
    phys, mag = counts.get("物理", 0), counts.get("法术", 0)

    early, late = counts.get("前期强", 0), counts.get("后期强", 0)
    if early - late >= 2:
        phase = "前期"
    elif late - early >= 2:
        phase = "后期"
    else:
        phase = "中期"

    if counts.get("强开", 0) >= 2:
        style = "强开团"
    elif counts.get("消耗", 0) >= 2:
        style = "消耗拉扯"
    elif counts.get("保护", 0) >= 2:
        style = "保排反打"
    elif counts.get("位移", 0) >= 3:
        style = "多位移突进"
    else:
        style = "常规阵地"

    win: list[str] = []
    if counts.get("前排", 0) >= 2:
        win.append("前排厚度足够，可以主动接团")
    if counts.get("强开", 0) >= 2:
        win.append("强开点多，先手容错高")
    if counts.get("消耗", 0) >= 2:
        win.append("消耗能力强，适合拉扯")
    if late >= 2:
        win.append("后期成长性高，拖到装备成型更强")
    if early >= 2:
        win.append("前期强势，适合主动找节奏")
    if not win:
        win.append("缺少明确胜负手，更依赖对位和个人发挥")

    risks: list[str] = []
    if counts.get("前排", 0) < 1:
        risks.append("没有稳定前排")
    if counts.get("控制", 0) < 2:
        risks.append("控制不足，怕对方强开")
    if counts.get("位移", 0) < 2:
        risks.append("位移少，怕强开和突进")
    if counts.get("回复", 0) < 1:
        risks.append("缺少回复，消耗战吃亏")
    if phys > 0 and mag == 0:
        risks.append("伤害类型单一（偏物理）")
    if mag > 0 and phys == 0:
        risks.append("伤害类型单一（偏法术）")

    return CompReport(tuple(heroes), known, total, counts,
                      {"physical": phys, "magic": mag}, phase, style, win, risks)


def summary(report: CompReport) -> str:
    if not report.signal_ok:
        return f"阵容信号不足（标签 {report.known}/{report.total}）"
    return (f"前排{report.counts.get('前排', 0)} 控制{report.counts.get('控制', 0)} "
            f"位移{report.counts.get('位移', 0)}｜{report.phase}｜{report.style}")


def detail(report: CompReport, max_win: int = 1, max_risk: int = 1) -> str:
    """胜负手 + 关键风险，给副屏小窗一行显示。信号不足时返回空串。"""
    if not report.signal_ok:
        return ""
    parts = []
    if report.win_conditions:
        parts.append("胜负手 " + "；".join(report.win_conditions[:max_win]))
    if report.risks:
        parts.append("风险 " + "；".join(report.risks[:max_risk]))
    return "｜".join(parts)
