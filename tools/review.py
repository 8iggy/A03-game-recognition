"""赛后复盘报告（P5）。

用法：
    python tools/review.py --db data/matches.db --list
    python tools/review.py --db data/matches.db --match 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from infer.report import build_report, fmt_t  # noqa: E402
from state.store import MatchStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="赛后复盘报告")
    ap.add_argument("--db", default=str(ROOT / "data" / "matches.db"))
    ap.add_argument("--match", type=int)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--events", type=int, default=15)
    a = ap.parse_args()
    store = MatchStore(a.db)
    try:
        if a.list or a.match is None:
            rows = store.matches()
            if not rows:
                print("还没有对局记录。")
                return
            for r in rows:
                print(f"#{r['id']:<4} {r['started_at']}  {fmt_t(r['duration'])}  {r['source'] or '-'}")
            return
        print(build_report(store, a.match, a.events))
    finally:
        store.close()


if __name__ == "__main__":
    main()
