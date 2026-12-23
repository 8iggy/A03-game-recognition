"""版本化静态数据表的统一读取入口。

约定（CLAUDE.md）：静态数据表带版本号，接口按版本取数。
调用方可以显式要求某个版本，版本不符直接抛 VersionMismatch，避免拿旧表算新版本。
不传 version 时只读取，返回 Dataset（含 version / verified 原始值）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


class VersionMismatch(ValueError):
    pass


@dataclass(frozen=True)
class Dataset:
    name: str
    version: str
    verified: bool
    data: dict

    def get(self, key: str, default=None):
        return self.data.get(key, default)


def load(name: str, version: str | None = None,
         folder: str | Path | None = None) -> Dataset:
    p = (Path(folder) if folder else DATA) / name
    raw = json.loads(p.read_text(encoding="utf-8"))
    v = str(raw.get("version", ""))
    if version is not None and v != version:
        raise VersionMismatch(f"{name} 版本 {v or '未知'} 与请求的 {version} 不符")
    return Dataset(name, v, bool(raw.get("verified", False)), raw)


def table(name: str, folder: str | Path | None = None) -> dict:
    return load(name, folder=folder).data


def versions(folder: str | Path | None = None) -> dict[str, str]:
    """列出目录下所有 JSON 表的版本，给检查工具用。"""
    root = Path(folder) if folder else DATA
    out: dict[str, str] = {}
    for p in sorted(root.glob("*.json")):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, dict) and "version" in raw:
            out[p.name] = str(raw["version"])
    return out
