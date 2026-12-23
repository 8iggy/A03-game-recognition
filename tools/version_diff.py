"""版本差异确认工具（P5）。

AI/人工解析官方公告得到结构化差异后，先预览，确认无误再写入静态表：

    python tools/version_diff.py changes.json            # 只预览
    python tools/version_diff.py changes.json --apply    # 写入并备份 .bak

changes.json 示例：
[
  {"table": "heroes.json", "path": ["heroes"], "op": "add", "value": "新英雄",
   "source": "2026-12 官方公告"},
  {"table": "hero_tags.json", "path": ["tags"], "op": "set", "key": "马超",
   "value": ["位移", "持续输出", "物理", "突进", "后期强"]}
]

写入时自动把表里的 version 更新为当天日期；原文件保留为 <name>.bak。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
OPS = {"add", "set", "remove"}


class DiffError(ValueError):
    pass


def _resolve(data: dict, path: list):
    node = data
    for key in path:
        if isinstance(node, list):
            node = node[int(key)]
        else:
            node = node[key]
    return node


def apply_changes(changes: list[dict], data_dir: Path | str = DATA,
                  apply: bool = False, today: str | None = None) -> list[dict]:
    data_dir = Path(data_dir)
    files: dict[str, dict] = {}
    preview: list[dict] = []
    for c in changes:
        table = str(c.get("table", ""))
        if not table or Path(table).name != table:
            raise DiffError(f"非法表名: {table!r}")
        op = c.get("op", "set")
        if op not in OPS:
            raise DiffError(f"未知操作: {op!r}")
        if table not in files:
            p = data_dir / table
            if not p.exists():
                raise FileNotFoundError(p)
            files[table] = {"path": p, "data": json.loads(p.read_text(encoding="utf-8"))}
        node = _resolve(files[table]["data"], c.get("path") or [])

        if op == "add":
            if not isinstance(node, list):
                raise DiffError(f"add 的目标不是数组: {c}")
            value = c.get("value")
            old = value if value in node else None
            if apply and value not in node:
                node.append(value)
            preview.append({"table": table, "op": op, "old": old, "new": value,
                            "source": c.get("source", "")})
        elif op == "set":
            if not isinstance(node, dict):
                raise DiffError(f"set 的目标不是对象: {c}")
            key = c.get("key")
            old = node.get(key)
            value = c.get("value")
            if apply:
                node[key] = value
            preview.append({"table": table, "op": op, "key": key, "old": old,
                            "new": value, "source": c.get("source", "")})
        else:
            if isinstance(node, dict):
                key = c.get("key")
                old = node.get(key)
                if apply and key in node:
                    del node[key]
            elif isinstance(node, list):
                value = c.get("value")
                old = value if value in node else None
                if apply and value in node:
                    node.remove(value)
            else:
                raise DiffError(f"remove 的目标类型不支持: {c}")
            preview.append({"table": table, "op": op, "old": old,
                            "new": None, "source": c.get("source", "")})

    if apply:
        today = today or date.today().isoformat()
        for table, info in files.items():
            p: Path = info["path"]
            data = info["data"]
            if "version" in data:
                data["version"] = today
            backup = p.with_suffix(p.suffix + ".bak")
            shutil.copy2(p, backup)
            p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return preview


def _print_preview(preview: list[dict]) -> None:
    if not preview:
        print("没有变更。")
        return
    for i, p in enumerate(preview, 1):
        old = p.get("old")
        new = p.get("new")
        print(f"{i}. [{p['table']}] {p['op']}"
              + (f" {p.get('key')}" if p.get("key") is not None else "")
              + f"：{old!r} → {new!r}"
              + (f"  （来源：{p['source']}）" if p.get("source") else ""))
    print(f"\n共 {len(preview)} 条。加 --apply 才会写入。")


def main() -> None:
    ap = argparse.ArgumentParser(description="版本差异预览/写入")
    ap.add_argument("changes", help="结构化差异 JSON 文件")
    ap.add_argument("--apply", action="store_true", help="确认写入（自动备份 .bak）")
    ap.add_argument("--data", default=str(DATA), help="静态数据目录")
    a = ap.parse_args()
    changes = json.loads(Path(a.changes).read_text(encoding="utf-8"))
    preview = apply_changes(changes, a.data, apply=a.apply)
    _print_preview(preview)
    if a.apply:
        print("已写入，原文件备份为 .bak。")


if __name__ == "__main__":
    main()
