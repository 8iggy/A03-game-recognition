"""点位 ↔ 英雄绑定（P1）。

小地图头像内部是英雄肖像，这是唯一的「这个点是谁」信号。头像只有约 20px，
所以只做模板匹配，不做识别模型：
- assets/hero_icons/<英雄名>.png：模板，用户从录像里采一次，之后跨对局复用；
- 没有模板或匹配不确信时返回空，由 --bind 手动绑定，绝不硬猜。

模板采集：tools/collect_icons.py。
"""
from __future__ import annotations

import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from recog.minimap import TPL_RING_R

ICON_DIR = Path(__file__).resolve().parent.parent / "assets" / "hero_icons"
SIZE = 32


def _prep(img: np.ndarray) -> np.ndarray | None:
    if img is None or img.size == 0:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(img)


def _imread(path: Path) -> np.ndarray | None:
    """cv2.imread 在 Windows 上读不了中文路径，走字节流。"""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def load_templates(folder: str | Path | None = None) -> dict[str, np.ndarray]:
    folder = Path(folder) if folder else ICON_DIR
    out: dict[str, np.ndarray] = {}
    if not folder.exists():
        return out
    for p in sorted(folder.glob("*.png")):
        g = _prep(_imread(p))
        if g is not None:
            out[p.stem] = g
    return out


class IconMatcher:
    def __init__(self, templates: dict[str, np.ndarray] | None = None,
                 folder: str | Path | None = None,
                 min_score: float = 0.55, min_margin: float = 0.05):
        self.templates = templates if templates is not None else load_templates(folder)
        self.min_score = float(min_score)
        self.min_margin = float(min_margin)

    def match(self, crop: np.ndarray) -> tuple[str, float, float] | None:
        g = _prep(crop)
        if g is None or not self.templates:
            return None
        scored = []
        for name, tpl in self.templates.items():
            r = cv2.matchTemplate(g, tpl, cv2.TM_CCOEFF_NORMED)
            v = float(r.max()) if r.size else -1.0
            if not np.isfinite(v):
                v = -1.0
            scored.append((name, v))
        scored.sort(key=lambda kv: -kv[1])
        top, score = scored[0]
        second = scored[1][1] if len(scored) > 1 else -1.0
        margin = score - second
        if score < self.min_score or margin < self.min_margin:
            return None
        return top, score, margin


def crop_icon(frame: np.ndarray, loc, x: float, y: float) -> np.ndarray | None:
    """按小地图归一化坐标裁头像内部（去掉圆环）。"""
    if frame is None or loc is None:
        return None
    h, w = frame.shape[:2]
    cx = int(round(loc.x + x * loc.w))
    cy = int(round(loc.y + y * loc.h))
    r = max(4, int(round(TPL_RING_R * loc.scale * 0.85)))
    x0, x1 = max(0, cx - r), min(w, cx + r)
    y0, y1 = max(0, cy - r), min(h, cy + r)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    return frame[y0:y1, x0:x1]


class HeroBinder:
    """多帧投票 + 阵容约束 + 手动覆盖。

    - 同一轨迹连续多帧匹配到同一英雄才绑定；
    - 同一阵营一个英雄只绑一条轨迹，重复的丢弃；
    - 手动绑定优先，且不参与自动匹配。
    """

    def __init__(self, matcher: IconMatcher | None = None,
                 min_votes: int = 2, min_consistency: float = 0.6,
                 client=None, ask_cooldown: float = 10.0):
        self.matcher = matcher if matcher is not None else IconMatcher()
        self.min_votes = int(min_votes)
        self.min_consistency = float(min_consistency)
        self.client = client
        self.ask_cooldown = float(ask_cooldown)
        self.votes: dict[int, Counter] = defaultdict(Counter)
        self.names: dict[int, str] = {}
        self.manual: dict[int, str] = {}
        self._asked: dict[int, float] = {}
        self._pending: set[int] = set()
        self._sides: dict[int, str] = {}
        self._lock = threading.Lock()

    def bind_manual(self, mapping: dict[int, str]) -> None:
        self.manual.update(mapping)

    def observe(self, frame: np.ndarray, loc, tracks,
                allowed: dict[str, set[str]] | None = None) -> dict[int, str]:
        for tr in tracks:
            if tr.id in self.manual or tr.status not in ("confirmed", "occluded"):
                continue
            crop = crop_icon(frame, loc, tr.x, tr.y)
            if crop is None:
                continue
            hit = self.matcher.match(crop)
            if hit is None:
                self._maybe_ask(tr, crop, allowed)
                continue
            hero = hit[0]
            if allowed is not None and hero not in allowed.get(tr.side, set()):
                continue
            self.votes[tr.id][hero] += 1
            c = self.votes[tr.id]
            hero, n = c.most_common(1)[0]
            if n >= self.min_votes and n / max(1, sum(c.values())) >= self.min_consistency:
                with self._lock:
                    self.names[tr.id] = hero
            else:
                # 模板匹配有分歧：低置信度时不显示名字，异步请 LLM 看一眼
                self._maybe_ask(tr, crop, allowed)
        return self.names_for(tracks)

    def _maybe_ask(self, tr, crop: np.ndarray,
                   allowed: dict[str, set[str]] | None) -> None:
        client = self.client
        if client is None or not getattr(client, "enabled", False):
            return
        if tr.id in self._pending or tr.id in self.manual:
            return
        now = time.monotonic()
        if now - self._asked.get(tr.id, -1e9) < self.ask_cooldown:
            return
        cand = sorted((allowed or {}).get(tr.side, set()))
        if not cand:
            return
        self._asked[tr.id] = now
        self._pending.add(tr.id)
        self._sides[tr.id] = tr.side
        threading.Thread(target=self._ask_work,
                         args=(tr.id, tr.side, crop.copy(), cand), daemon=True).start()

    def _ask_work(self, track_id: int, side: str, image: np.ndarray,
                  cand: list[str]) -> None:
        try:
            prompt = ("这是王者荣耀小地图上的一个英雄头像，尺寸很小、可能有遮挡。"
                      f"候选英雄：{'、'.join(cand)}。"
                      "只输出其中一个英雄名；无法确定就输出「未知」。不要解释。")
            out = (self.client.complete(prompt, image, max_tokens=50) or "").strip()
            hero = next((h for h in cand if h and h in out), "")
            if not hero:
                return
            with self._lock:
                taken = {v for k, v in self.names.items()
                         if k != track_id and self._sides.get(k) == side}
                if hero in taken:
                    return
                self.names[track_id] = hero
        finally:
            self._pending.discard(track_id)

    def names_for(self, tracks) -> dict[int, str]:
        out: dict[int, str] = {}
        claimed: set[tuple[str, str]] = set()
        with self._lock:
            names = dict(self.names)
        order = sorted((t for t in tracks if t.id in names),
                       key=lambda t: -sum(self.votes[t.id].values()))
        for tr in order:
            h = names[tr.id]
            if (tr.side, h) in claimed:
                continue          # 同阵营重复绑定：宁可让另一个显示未知
            claimed.add((tr.side, h))
            out[tr.id] = h
        out.update(self.manual)
        return out


def allowed_from_roster(roster: dict | None) -> dict[str, set[str]] | None:
    """阵容把每方候选限制在 5 个英雄内。蓝方 = 我方（小地图视角的友方）。"""
    if not roster:
        return None
    blue = {h for (side, _), h in roster.items() if side == "blue" and h and h != "?"}
    red = {h for (side, _), h in roster.items() if side == "red" and h and h != "?"}
    if not blue and not red:
        return None
    return {"ally": blue, "self": blue, "enemy": red}


def parse_bind(spec: str) -> dict[int, str]:
    """'enemy#3=韩信,ally#1=关羽' → {3: '韩信', 1: '关羽'}。"""
    out: dict[int, str] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"([a-z]+)#(\d+)=(.+)", part)
        if not m:
            raise ValueError(f"绑定格式错误: {part!r}（应为 side#id=英雄）")
        out[int(m.group(2))] = m.group(3).strip()
    return out
