"""导入全服 ban/pick 率（P4 数据准备）。

CSV 两列或三列：英雄, ban率, 选择率。支持 0.42 或 42%。

    python tools/import_stats.py stats.csv            # 预览
    python tools/import_stats.py stats.csv --apply    # 写入 data/ban_priors.json

导入后标记 verified=false，BP 推断会把它当先验用，但界面仍会提示数据未实测。
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
HEADERS = {"英雄", "hero", "Hero", "HERO"}


def _rate(s: str) -> float:
    s = str(s).strip()
    if not s:
        return 0.0
    pct = s.endswith("%")
    v = float(s.rstrip("%"))
    if pct or v > 1.0:
        v /= 100.0
    return max(0.0, min(1.0, v))


def parse_stats_csv(text: str) -> dict:
    out = {"bans": {}, "picks": {}}
    for row in csv.reader(io.StringIO(text)):
        row = [c.strip() for c in row]
        if len(row) < 2:
            continue
        hero = row[0].lstrip("﻿")
        if not hero or hero in HEADERS:
            continue
        try:
            ban = _rate(row[1])
            pick = _rate(row[2]) if len(row) > 2 else 0.0
        except ValueError:
            continue
        out["bans"][hero] = ban
        out["picks"][hero] = pick
    return out


def save_stats(stats: dict, path: Path, source: str) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data.setdefault("version", date.today().isoformat())
    data["version"] = date.today().isoformat()
    data["source"] = source
    data["verified"] = False
    data["bans"] = stats["bans"]
    data["picks"] = stats["picks"]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="导入全服 ban/pick 率")
    ap.add_argument("csv")
    ap.add_argument("--out", default=str(DATA / "ban_priors.json"))
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    csv_path = Path(a.csv)
    stats = parse_stats_csv(csv_path.read_text(encoding="utf-8-sig"))
    n = len(stats["bans"])
    print(f"解析到 {n} 个英雄。前 5 条：")
    for i, (h, v) in enumerate(list(stats["bans"].items())[:5]):
        print(f"  {h}: ban {v:.1%}  pick {stats['picks'].get(h, 0):.1%}")
    if not a.apply:
        print("预览模式，加 --apply 才会写入。")
        return
    out = Path(a.out)
    save_stats(stats, out, str(csv_path))
    print(f"已写入 {out}（verified=false，需用户实测后手动确认）。")


if __name__ == "__main__":
    main()
