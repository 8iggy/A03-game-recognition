"""BP 贝叶斯推断（推断层）。

P(想选 B | 禁 A) ∝ P(选 B) × P(禁 A | 想选 B)
P(禁 A | 想选 B) 用「A 越克制 B，越可能被想抢 B 的一方禁掉」近似：
    ∝ 全服 ban 率(A) × (0.15 + 克制强度(A, B))

反向用同一套逻辑给我方禁位建议：
    禁 A 的收益 ≈ 信息量 × Σ P(我方想选 B) × 克制强度(A, B)
    信息量 ≈ -log(全服 ban 率 A)

数据表为空或覆盖率不足时返回「信号不足」，不硬编。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DraftState:
    blue_bans: tuple[str, ...] = ()
    red_bans: tuple[str, ...] = ()
    blue_picks: tuple[str, ...] = ()
    red_picks: tuple[str, ...] = ()

    def bans(self, side: str) -> tuple[str, ...]:
        return self.blue_bans if side == "blue" else self.red_bans

    def picks(self, side: str) -> tuple[str, ...]:
        return self.blue_picks if side == "blue" else self.red_picks

    def taken(self) -> set[str]:
        return set(self.blue_bans + self.red_bans + self.blue_picks + self.red_picks)


@dataclass(frozen=True)
class Branch:
    hero: str
    prob: float
    responses: tuple[str, ...] = ()


@dataclass(frozen=True)
class BanSuggestion:
    hero: str
    score: float
    reason: str


@dataclass
class Inference:
    branches: list = field(default_factory=list)
    note: str = ""
    confident: bool = False

    @property
    def ok(self) -> bool:
        return bool(self.branches)


def _load(name: str, version: str | None = None) -> dict:
    from state.datasets import load
    return load(name, version=version).data


class DraftExpert:
    def __init__(self, priors: dict | None = None, tags: dict | None = None,
                 counters: dict | None = None):
        priors = priors if priors is not None else _load("ban_priors.json")
        self.ban_rates: dict[str, float] = {
            k: float(v) for k, v in (priors.get("bans") or {}).items() if float(v) > 0
        }
        self.pick_rates: dict[str, float] = {
            k: float(v) for k, v in (priors.get("picks") or {}).items() if float(v) > 0
        }
        tags = tags if tags is not None else _load("hero_tags.json")["tags"]
        self.tags: dict[str, list[str]] = tags
        counters = counters if counters is not None else _load("counters.json")
        self.rules: list[dict] = list(counters.get("tag_rules") or [])
        self.hero_pairs: dict[str, float] = {
            k: float(v) for k, v in (counters.get("hero_pairs") or {}).items()
        }

    # ------------------------------------------------------------------
    def strength(self, attacker: str, victim: str) -> float:
        """attacker 对 victim 的克制强度，0..1。"""
        ta = self.tags.get(attacker, [])
        tb = self.tags.get(victim, [])
        if not ta or not tb:
            return 0.0
        s = 0.0
        for r in self.rules:
            if r["attacker"] not in ta:
                continue
            if "victim" in r and r["victim"] in tb:
                s += float(r.get("weight", 0.0))
            elif "victim_lacks" in r and r["victim_lacks"] not in tb:
                s += float(r.get("weight", 0.0))
        s += self.hero_pairs.get(f"{attacker}>{victim}", 0.0)
        return min(1.0, s)

    # ------------------------------------------------------------------
    def matchups(self, state: DraftState, side: str = "blue", top: int = 2,
                 min_strength: float = 0.35) -> list[tuple[str, str, float]]:
        """对位克制（功能 #4）：敌方对我方的克制对，[(敌方, 我方, 强度)]，按强度降序。"""
        other = "red" if side == "blue" else "blue"
        out: list[tuple[str, str, float]] = []
        for ours in state.picks(side):
            for theirs in state.picks(other):
                s = self.strength(theirs, ours)
                if s >= min_strength:
                    out.append((theirs, ours, round(s, 3)))
        out.sort(key=lambda x: (-x[2], x[0]))
        return out[:top]

    def _available_picks(self, state: DraftState) -> dict[str, float]:
        taken = state.taken()
        return {h: r for h, r in self.pick_rates.items() if h not in taken}

    # ------------------------------------------------------------------
    def infer_pick(self, state: DraftState, side: str = "red", top: int = 3) -> Inference:
        """从某方自己的禁位反推他下一步想选谁。"""
        cand = self._available_picks(state)
        if not cand:
            return Inference([], "信号不足：缺少全服选择率（data/ban_priors.json）")
        total = sum(cand.values())
        if total <= 0:
            return Inference([], "信号不足：选择率数据为空")
        prior = {h: r / total for h, r in cand.items()}

        observed = state.bans(side)
        rates = [self.ban_rates.get(a, 0.0) for a in observed]
        has_ban_data = any(r > 0 for r in rates)
        post: dict[str, float] = {}
        for b, p0 in prior.items():
            like = 1.0
            for a, br in zip(observed, rates):
                if br <= 0:
                    continue
                like *= br * (0.15 + self.strength(a, b))
            post[b] = p0 * max(like, 1e-12)
        s = sum(post.values())
        if s <= 0:
            return Inference([], "信号不足：禁位和克制数据都不足")
        post = {h: v / s for h, v in post.items()}

        taken = state.taken()
        branches = []
        for h, p in sorted(post.items(), key=lambda kv: -kv[1])[:top]:
            resp = [c for c in self.tags
                    if c not in taken and c != h and self.strength(c, h) >= 0.4]
            resp.sort(key=lambda c: -self.strength(c, h))
            branches.append(Branch(h, round(p, 3), tuple(resp[:2])))
        note = "" if has_ban_data else "禁位数据不足，仅按选择率先验"
        confident = has_ban_data and branches[0].prob >= 0.35
        return Inference(branches, note, confident)

    def suggest_bans(self, state: DraftState, side: str = "blue", top: int = 3) -> Inference:
        """反向：为了保住我方想选的英雄，优先禁掉克制他的。"""
        ours = state.picks(side)
        if ours:
            weights = {h: 1.0 / len(ours) for h in ours}
        else:
            cand = self._available_picks(state)
            if not cand:
                return Inference([], "信号不足：缺少全服选择率，无法确定我方想选谁")
            tot = sum(cand.values())
            weights = {h: r / tot for h, r in cand.items()}
            weights = dict(sorted(weights.items(), key=lambda kv: -kv[1])[:5])
            tot = sum(weights.values())
            weights = {h: v / tot for h, v in weights.items()}

        taken = state.taken()
        avail = {h: r for h, r in self.ban_rates.items() if h not in taken}
        if not avail:
            return Inference([], "信号不足：缺少全服 ban 率（data/ban_priors.json）")

        scored: list[BanSuggestion] = []
        for a, br in avail.items():
            info = -math.log(max(br, 0.01))
            threat = sum(w * self.strength(a, b) for b, w in weights.items())
            score = info * threat
            if score <= 0:
                continue
            target = max(weights, key=lambda b: self.strength(a, b))
            scored.append(BanSuggestion(
                a, round(score, 3),
                f"克制 {target}（{self.strength(a, target):.0%}），全服 ban 率 {br:.0%}"))
        if not scored:
            return Inference([], "信号不足：克制数据不足，给不出禁位建议")
        scored.sort(key=lambda s: (-s.score, s.hero))
        return Inference(scored[:top], "", confident=True)


def matchup_text(pairs: list[tuple[str, str, float]], limit: int = 2) -> str:
    """对位克制一行文本：敌方英雄克我方谁，带强度。没有数据返回空串。"""
    return "、".join(f"{e}克{o} {s:.0%}" for e, o, s in pairs[:limit])


def summary(inf: Inference, limit: int = 2, with_responses: bool = False) -> str:
    if not inf.branches:
        return inf.note or "信号不足"
    if isinstance(inf.branches[0], BanSuggestion):
        return "禁位: " + "、".join(f"{b.hero}({b.score:.2f})" for b in inf.branches[:limit])
    items = []
    for b in inf.branches[:limit]:
        t = f"{b.hero} {b.prob:.0%}"
        if with_responses and getattr(b, "responses", ()):
            t += "（应答 " + "/".join(b.responses[:2]) + "）"
        items.append(t)
    return "倾向: " + "、".join(items)
