"""加载页（VS 页）识别：读出双方 10 张英雄卡上印的「皮肤名 英雄名」。

版式（归一化到整帧宽高）：上排 5 张卡 = 蓝方，下排 5 张 = 红方；
每张卡下半部有一行或多行（「皮肤名」「英雄名」），再下面是「巅峰召唤师N」。
位置按比例切，不写死像素。

做法：把 10 条名字带拼成一张竖图，一次 OCR，按行归属回槽位。
单次约 2 秒，只在前 3 分钟、小地图还没锁定时跑，且在后台线程里。
识别结果按槽位多帧投票；票数不足就不认（宁可漏报，不要误报）。
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 1920x1080 实测折算成比例
COL_X = (0.247, 0.374, 0.501, 0.628, 0.755)
CARD_W = 0.115
ROW_Y = {"blue": 0.345, "red": 0.795}
NAME_H = 0.05
STRIP_W, STRIP_H, PAD = 440, 108, 14

SIDES = ("blue", "red")
SLOTS = range(5)

_ocr = None
_ocr_lock = threading.Lock()


def _get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def _read(img: np.ndarray) -> list:
    # 加载页和 BP 各有一个后台线程，RapidOCR 实例不能并发推理
    with _ocr_lock:
        res, _ = _get_ocr()(img)
    return res or []


@dataclass
class LoadingCard:
    side: str          # blue / red
    slot: int          # 0..4，从左到右
    text: str          # 该槽位读到的一行或多行原文
    conf: float


def load_heroes(path: str | None = None, version: str | None = None) -> list[str]:
    from state.datasets import load
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8"))["heroes"]
    return list(load("heroes.json", version=version).data["heroes"])


def resolve_hero(text: str, heroes: list[str]) -> str | None:
    """OCR 文本形如「皮肤名 英雄名」，去噪后取最长的末尾匹配；匹配不到返回 None。"""
    t = re.sub(r"[^一-鿿]+$", "", text.replace(" ", ""))
    for h in sorted(heroes, key=len, reverse=True):
        if t.endswith(h):
            return h
    return None


def _strip(frame: np.ndarray, side: str, slot: int) -> np.ndarray:
    h, w = frame.shape[:2]
    cy = ROW_Y[side]
    y0, y1 = int((cy - NAME_H / 2) * h), int((cy + NAME_H / 2) * h)
    cx = COL_X[slot]
    x0, x1 = int((cx - CARD_W / 2) * w), int((cx + CARD_W / 2) * w)
    crop = frame[y0:y1, x0:x1]
    import cv2
    return cv2.resize(crop, (STRIP_W, STRIP_H))


def _montage(frame: np.ndarray) -> tuple[np.ndarray, list[tuple[str, int]]]:
    keys, strips = [], []
    for side in SIDES:
        for slot in SLOTS:
            keys.append((side, slot))
            strips.append(_strip(frame, side, slot))
    mont = np.zeros((len(strips) * (STRIP_H + PAD) + PAD, STRIP_W, 3), np.uint8)
    for i, s in enumerate(strips):
        y = PAD + i * (STRIP_H + PAD)
        mont[y:y + STRIP_H] = s
    return mont, keys


def _slot_of(yc: float, n: int) -> int:
    idx = int((yc - PAD) // (STRIP_H + PAD))
    return idx if 0 <= idx < n else -1


def read_cards(frame: np.ndarray) -> list[LoadingCard]:
    """一次 OCR 读出所有卡片的文字。同一槽位的多行按出现顺序拼起来。"""
    mont, keys = _montage(frame)
    lines: dict[int, list[tuple[float, str, float]]] = defaultdict(list)
    for box, text, conf in _read(mont):
        idx = _slot_of((box[0][1] + box[2][1]) / 2, len(keys))
        if idx >= 0:
            lines[idx].append(((box[0][1] + box[2][1]) / 2, text.strip(), float(conf)))
    out = []
    for idx, hits in lines.items():
        hits.sort()
        side, slot = keys[idx]
        out.append(LoadingCard(side, slot, " ".join(t for _, t, _ in hits),
                               max(c for _, _, c in hits)))
    return out


def read_roster(cards: list[LoadingCard], heroes: list[str]) -> dict[tuple[str, int], str | None]:
    """单帧：每个槽位按精确末尾匹配取英雄名。"""
    out: dict[tuple[str, int], str | None] = {}
    for c in cards:
        h = resolve_hero(c.text, heroes)
        if h or (c.side, c.slot) not in out:
            out[(c.side, c.slot)] = h
    return out


def vote_slots(frames_cards: list[list[LoadingCard]], heroes: list[str],
               min_votes: int = 2) -> dict[tuple[str, int], str | None]:
    """多帧按槽位投票；票数不足 min_votes 的槽位输出 None。"""
    votes: dict[tuple[str, int], Counter] = defaultdict(Counter)
    for cards in frames_cards:
        for c in cards:
            h = resolve_hero(c.text, heroes)
            if h:
                votes[(c.side, c.slot)][h] += 1
    out: dict[tuple[str, int], str | None] = {}
    for side in SIDES:
        for slot in SLOTS:
            cnt = votes.get((side, slot))
            out[(side, slot)] = cnt.most_common(1)[0][0] if cnt and cnt.most_common(1)[0][1] >= min_votes else None
    return out


class LoadingRecognizer:
    """后台线程识别加载页，不阻塞识别主循环。

    offer() 只在开局阶段调用；每 poll 秒处理一帧。
    单帧能认出 >= min_card_hits 个英雄才收进投票，避免局内画面产生噪声。
    所有槽位都有票数（>= min_votes）后停止，调用 on_ready(roster)。
    """

    def __init__(self, heroes=None, poll: float = 0.4, deadline: float = 180.0,
                 min_votes: int = 2, min_card_hits: int = 6, on_ready=None,
                 client=None):
        self.heroes = heroes or load_heroes()
        self.poll = poll
        self.deadline = deadline
        self.min_votes = min_votes
        self.min_card_hits = min_card_hits
        self.on_ready = on_ready
        self.client = client
        self.roster: dict[tuple[str, int], str | None] = {}
        self.done = False
        self._last_montage: np.ndarray | None = None
        self._llm_started = False
        self._frames: list[list[LoadingCard]] = []
        self._slot_frames: dict[tuple[str, int], Counter] = defaultdict(Counter)
        self._pending: tuple[np.ndarray, float] | None = None
        self._last_proc = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def offer(self, frame: np.ndarray, t: float) -> None:
        if self.done or self._stop.is_set() or t > self.deadline:
            return
        with self._lock:
            self._pending = (frame, t)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def _work(self) -> None:
        while not self._stop.is_set():
            if self.done:
                self._stop.wait(0.2)
                continue
            with self._lock:
                item, self._pending = self._pending, None
            if item is None or time.monotonic() - self._last_proc < self.poll:
                self._stop.wait(0.1)
                continue
            self._last_proc = time.monotonic()
            frame, t = item
            if t > self.deadline:
                self.done = True
                continue
            try:
                cards = read_cards(frame)
            except Exception:
                continue
            hits = [resolve_hero(c.text, self.heroes) for c in cards]
            if sum(1 for h in hits if h) < self.min_card_hits:
                continue
            if self.client is not None and self.client.enabled:
                self._last_montage = _montage(frame)[0]
            self._frames.append(cards)
            for c in cards:
                h = resolve_hero(c.text, self.heroes)
                if h:
                    self._slot_frames[(c.side, c.slot)][h] += 1
            if all(self._slot_frames[(s, i)].most_common(1)
                   and self._slot_frames[(s, i)].most_common(1)[0][1] >= self.min_votes
                   for s in SIDES for i in SLOTS):
                self.roster = vote_slots(self._frames, self.heroes, self.min_votes)
                self.done = True
                if self.on_ready:
                    self.on_ready(dict(self.roster))

    def finish(self) -> None:
        """加载页结束（小地图已锁定）时收尾：用已有投票出结果，单票但无冲突的槽位也接受。"""
        if self.done or not self._frames:
            return
        self.roster = vote_slots(list(self._frames), self.heroes, 1)
        self.done = True
        if self.on_ready:
            self.on_ready(dict(self.roster))
        self._llm_fix()

    def _llm_fix(self) -> None:
        """OCR 有读不出的槽位时，异步让 LLM 看一眼名字带大图，只补空槽。"""
        if self._llm_started or self.client is None or not self.client.enabled:
            return
        if self._last_montage is None:
            return
        if all(self.roster.values()):
            return
        self._llm_started = True
        img = self._last_montage.copy()
        threading.Thread(target=self._llm_work, args=(img,), daemon=True).start()

    def _llm_work(self, montage: np.ndarray) -> None:
        keys = [f"{side}{i}" for side in SIDES for i in SLOTS]
        prompt = ("图中是从加载页裁出的 10 条英雄名字带，从上到下依次对应 "
                  + "、".join(keys) + "。\n"
                  f"已知英雄名单：{'、'.join(self.heroes[:200])}\n"
                  "请只输出 JSON 对象，读出的槽位写英雄名，读不出就省略该键。"
                  "不要解释，不要代码块。")
        out = self.client.complete(prompt, montage, max_tokens=300)
        mapping = _parse_name_map(out)
        if not mapping:
            return
        merged = dict(self.roster)
        used = {v for v in merged.values() if v}
        for side in SIDES:
            for i in SLOTS:
                if merged.get((side, i)):
                    continue
                h = resolve_hero(mapping.get(f"{side}{i}", ""), self.heroes)
                if h and h not in used:
                    merged[(side, i)] = h
                    used.add(h)
        if merged != self.roster:
            self.roster = merged
            if self.on_ready:
                self.on_ready(dict(self.roster))


def _parse_name_map(text: str | None) -> dict[str, str]:
    """从 LLM 回复里抠 JSON 对象；容忍代码块和前后解释。"""
    if not text:
        return {}
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(t[start:end + 1])
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if v}
