"""版本公告 → 结构化差异（P5 上游）。

LLM 只负责把官方公告整理成 changes.json 的结构，**不直接写表**。
写表仍走 tools/version_diff.py 的人工确认流程。
LLM 未配置时返回空列表，由工具打印使用说明。
"""
from __future__ import annotations

import json
import re


TABLE_WHITELIST = {
    "heroes.json", "hero_tags.json", "items.json", "counters.json",
    "ban_priors.json", "lane_model.json", "jungle_model.json",
}
OPS = {"add", "set", "remove"}

PROMPT = """你是王者荣耀数据维护助手。阅读下面的版本更新公告，提取所有能被结构化记录的改动。

只输出 JSON 数组，不要解释，不要 Markdown 代码块。每项格式：
{"table": "<数据表>", "path": ["字段路径"], "op": "add|set|remove", "key": "<可选>", "value": <新值>, "source": "公告日期或标题"}

可用数据表：heroes.json（英雄名单）、hero_tags.json（英雄标签）、items.json（装备）、
counters.json（克制规则）、ban_priors.json（ban/选择率）、lane_model.json、jungle_model.json。
只记录公告里明确写出的数值或名单变化；推测、社区传言一律不要写。

公告原文：
---
{text}
---"""


def _extract_json(text: str) -> list:
    if not text:
        return []
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    start, end = t.find("["), t.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        data = json.loads(t[start:end + 1])
    except Exception:
        return []
    return data if isinstance(data, list) else []


def _valid(change) -> bool:
    if not isinstance(change, dict):
        return False
    if change.get("table") not in TABLE_WHITELIST:
        return False
    path = change.get("path")
    if not isinstance(path, list) or not path:
        return False
    if any(not isinstance(p, str) or p in ("", ".", "..") or "/" in p or "\\" in p
           for p in path):
        return False
    if change.get("op") not in OPS:
        return False
    if change["op"] in ("add", "set") and "value" not in change:
        return False
    return True


def parse_changes(text: str, client) -> list[dict]:
    """公告原文 → 合法的 changes 列表；LLM 关闭或输出不可解析时返回空列表。"""
    if not client.enabled or not text.strip():
        return []
    out = client.complete(PROMPT.replace("{text}", text[:20000]))
    return [c for c in _extract_json(out) if _valid(c)]
