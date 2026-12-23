"""事件流：WorldState 的所有变化都以事件形式记录。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Event:
    t: float
    kind: str                       # 例如 track_confirmed / track_missing / track_reacquired / minimap_hidden
    data: dict[str, Any] = field(default_factory=dict)


class EventStream:
    def __init__(self, maxlen: int = 5000):
        self.events: deque[Event] = deque(maxlen=maxlen)
        self._subs: list[Callable[[Event], None]] = []

    def emit(self, t: float, kind: str, **data) -> Event:
        e = Event(t, kind, data)
        self.events.append(e)
        for fn in self._subs:
            fn(e)
        return e

    def subscribe(self, fn: Callable[[Event], None]) -> None:
        self._subs.append(fn)

    def since(self, t: float) -> list[Event]:
        return [e for e in self.events if e.t >= t]
