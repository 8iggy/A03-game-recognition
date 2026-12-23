"""SQLite 对局记录（数据层）。

每局记录：元信息、事件流、经济快照。训练/复盘都从这里取数。
所有写入可跨线程（识别线程与 UI 线程），连接检查关闭并加锁。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    source TEXT,
    duration REAL DEFAULT 0,
    roster TEXT,
    meta TEXT
);
CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL,
    t REAL NOT NULL,
    kind TEXT NOT NULL,
    data TEXT
);
CREATE TABLE IF NOT EXISTS snapshots(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER NOT NULL,
    t REAL NOT NULL,
    data TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_match ON events(match_id, t);
CREATE INDEX IF NOT EXISTS idx_snapshots_match ON snapshots(match_id, t);
"""


def _json(obj: Any) -> str:
    def default(o):
        if is_dataclass(o):
            return asdict(o)
        if isinstance(o, (tuple, set)):
            return list(o)
        return str(o)
    return json.dumps(obj, ensure_ascii=False, default=default)


def _roster_json(roster: dict | None) -> str | None:
    if not roster:
        return None
    out = {}
    for k, v in roster.items():
        key = f"{k[0]}{k[1]}" if isinstance(k, tuple) and len(k) == 2 else str(k)
        out[key] = v
    return json.dumps(out, ensure_ascii=False)


class MatchStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------
    def begin(self, source: str = "", started_at: str | None = None, meta: dict | None = None) -> int:
        started_at = started_at or datetime.now().isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO matches(started_at, source, meta) VALUES(?,?,?)",
                (started_at, source, _json(meta or {})),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def add_event(self, match_id: int, event) -> None:
        t = float(getattr(event, "t", 0.0))
        kind = getattr(event, "kind", "unknown")
        data = getattr(event, "data", {})
        with self._lock:
            self._conn.execute(
                "INSERT INTO events(match_id, t, kind, data) VALUES(?,?,?,?)",
                (match_id, t, kind, _json(data)),
            )
            self._conn.commit()

    def add_snapshot(self, match_id: int, snapshot) -> None:
        t = float(getattr(snapshot, "t", 0.0))
        with self._lock:
            self._conn.execute(
                "INSERT INTO snapshots(match_id, t, data) VALUES(?,?,?)",
                (match_id, t, _json(snapshot)),
            )
            self._conn.commit()

    def finish(self, match_id: int, duration: float = 0.0,
               roster: dict | None = None, meta: dict | None = None) -> None:
        with self._lock:
            row = self._conn.execute("SELECT meta FROM matches WHERE id=?", (match_id,)).fetchone()
            old = json.loads(row["meta"]) if row and row["meta"] else {}
            old.update(meta or {})
            self._conn.execute(
                "UPDATE matches SET duration=?, roster=COALESCE(?, roster), meta=? WHERE id=?",
                (float(duration), _roster_json(roster), _json(old), match_id),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    def matches(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM matches ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def match(self, match_id: int) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM matches WHERE id=?", (match_id,)).fetchone()
        return dict(r) if r else None

    def events(self, match_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT t, kind, data FROM events WHERE match_id=? ORDER BY t, id", (match_id,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["data"] = json.loads(d["data"]) if d["data"] else {}
            out.append(d)
        return out

    def snapshots(self, match_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT t, data FROM snapshots WHERE match_id=? ORDER BY t", (match_id,)
            ).fetchall()
        return [{"t": r["t"], "data": json.loads(r["data"])} for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class MatchRecorder:
    """把 EventStream 和经济快照写进 SQLite。"""

    def __init__(self, store: MatchStore, source: str = "", meta: dict | None = None):
        self.store = store
        self.source = source
        self.meta = meta or {}
        self.match_id: int | None = None
        self.t0 = 0.0

    def start(self, t: float = 0.0) -> int:
        self.t0 = t
        self.match_id = self.store.begin(self.source, meta=self.meta)
        return self.match_id

    def on_event(self, event) -> None:
        if self.match_id is not None:
            self.store.add_event(self.match_id, event)

    def add_snapshot(self, snapshot) -> None:
        if self.match_id is not None:
            self.store.add_snapshot(self.match_id, snapshot)

    def finish(self, t: float, roster: dict | None = None) -> None:
        if self.match_id is not None:
            self.store.finish(self.match_id, max(0.0, t - self.t0), roster=roster, meta=self.meta)
