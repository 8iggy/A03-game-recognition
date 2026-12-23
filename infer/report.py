"""赛后复盘报告（P5）。

从 SQLite 里取对局、事件和经济快照，生成 Markdown 文本。
CLI（tools/review.py）和主程序（--report）共用同一份实现。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from infer.metrics import event_metrics
from state.store import MatchStore

KEY_EVENTS = {"track_missing", "track_reacquired", "roster"}


def fmt_t(t: float) -> str:
    m, s = divmod(int(max(0.0, t)), 60)
    return f"{m:02d}:{s:02d}"


def build_report(store: MatchStore, match_id: int, max_events: int = 15) -> str:
    m = store.match(match_id)
    if not m:
        return f"对局 #{match_id} 不存在"
    events = store.events(match_id)
    met = event_metrics(events)
    roster = json.loads(m["roster"]) if m.get("roster") else {}
    lines = [f"# 对局 #{match_id}", ""]
    lines.append(f"- 开始：{m['started_at']}　时长：{fmt_t(m['duration'])}　来源：{m['source'] or '-'}")
    if roster:
        blue = " ".join(roster.get(f"blue{i}") or "?" for i in range(5))
        red = " ".join(roster.get(f"red{i}") or "?" for i in range(5))
        lines.append(f"- 蓝方：{blue}")
        lines.append(f"- 红方：{red}")
    lines += ["", "## 跟踪"]
    lines.append(f"- 消失事件 {met['missing']} 次，重获 {met['reacquired']} 次"
                 f"（强制认领 {met['forced']}，重获率 {met['reacquire_rate']:.0%}）")
    lines.append(f"- 重获时平均已消失 {met['mean_missing_for']:.1f}s，最长 {met['max_missing_for']:.1f}s")
    snaps = store.snapshots(match_id)
    if snaps:
        lines.append(f"- 经济快照 {len(snaps)} 次")
    interesting = [e for e in events if e["kind"] in KEY_EVENTS]
    if interesting:
        lines += ["", "## 事件时间线", ""]
        for e in interesting[-max_events:]:
            d = e.get("data") or {}
            if e["kind"] == "roster":
                continue
            extra = ""
            if e["kind"] == "track_missing":
                extra = f" {d.get('side', '')} #{d.get('id', '')}"
            elif e["kind"] == "track_reacquired":
                extra = (f" 消失 {d.get('missing_for', '?')}s"
                         + ("（强制）" if d.get("forced") else ""))
            lines.append(f"- {fmt_t(e['t'])} {e['kind']}{extra}")
    return "\n".join(lines)


def write_report(store: MatchStore, match_id: int, folder: str | Path,
                 max_events: int = 15) -> Path | None:
    """写 Markdown 到 folder，返回文件路径；对局不存在时返回 None。"""
    text = build_report(store, match_id, max_events)
    if text.startswith("对局 #") and "不存在" in text:
        return None
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"match_{match_id:04d}_{datetime.now():%Y%m%d_%H%M%S}.md"
    path.write_text(text, encoding="utf-8")
    return path
