"""小地图定位与红蓝点检测。

定位：多尺度模板匹配找小地图（不写死坐标），锁定后定期复核。
检测：英雄头像外圈是红/蓝/绿（绿=自己）的圆环，用颜色掩码 + 环形卷积找圆心。
输出坐标统一归一化到 [0,1]，(0,0) 为小地图左上角。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "templates"

# 模板取自 1920x1080 画面，头像圆环半径约 17px
TPL_RING_R = 17.0


@dataclass
class Dot:
    side: str           # "ally" / "enemy" / "self"
    x: float            # 归一化坐标
    y: float
    score: float        # 环形匹配得分 0~1
    green: float = 0.0  # 头像外侧一圈的强绿色占比（自己的头像外侧有一段绿弧，位置不固定）


@dataclass
class MinimapLoc:
    x: int
    y: int
    w: int
    h: int
    scale: float        # 相对模板的缩放
    score: float


@dataclass
class HsvRange:
    ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]]

    def mask(self, hsv: np.ndarray) -> np.ndarray:
        m = None
        for lo, hi in self.ranges:
            r = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            m = r if m is None else (m | r)
        return m


# 阈值来自 B 站 1080p 视频，真实投屏需要重新校准
DEFAULT_COLORS = {
    "ally": HsvRange([((90, 40, 130), (114, 255, 255))]),
    "enemy": HsvRange([((0, 90, 140), (14, 255, 255)), ((166, 90, 140), (180, 255, 255))]),
    "self": HsvRange([((35, 40, 100), (85, 255, 255))]),
}


class MinimapLocator:
    """在整帧左上区域多尺度搜索小地图。

    TM_CCOEFF_NORMED 得分参考（B 站 1080p 样本）：
    干净开局 ~0.75；对局中图标多时 0.35~0.65；加载页/结算误匹配 0.3~0.5；经济面板打开 <0.3。
    所以首次锁定：得分 ≥ lock_score 立即锁定；≥ vote_score 时要连续几次搜索落在同一位置才锁定。
    锁定后只在原位置附近复核，用低阈值。
    """

    def __init__(self, lock_score: float = 0.55, vote_score: float = 0.28, keep_score: float = 0.25,
                 min_color_agree: float = 0.65):
        self.tpl = cv2.imread(str(ASSETS / "minimap_1080.png"))
        self.mask = cv2.imread(str(ASSETS / "minimap_1080_mask.png"), cv2.IMREAD_GRAYSCALE)
        if self.tpl is None or self.mask is None:
            raise FileNotFoundError(f"缺少小地图模板: {ASSETS}")
        self.lock_score = lock_score
        self.vote_score = vote_score
        self.min_color_agree = min_color_agree
        self.keep_score = keep_score
        self._scaled: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def _tpl_at(self, scale: float) -> tuple[np.ndarray, np.ndarray]:
        key = round(scale, 4)
        if key not in self._scaled:
            tpl = cv2.resize(self.tpl, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            msk = cv2.resize(self.mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            if len(self._scaled) > 64:
                self._scaled.clear()
            self._scaled[key] = (tpl, msk)
        return self._scaled[key]

    def _match(self, region: np.ndarray, scale: float) -> tuple[float, tuple[int, int]]:
        tpl, msk = self._tpl_at(scale)
        if tpl.shape[0] > region.shape[0] or tpl.shape[1] > region.shape[1]:
            return -1.0, (0, 0)
        r = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED, mask=msk)
        r[~np.isfinite(r)] = 0
        _, mx, _, loc = cv2.minMaxLoc(r)
        return float(mx), loc

    def search(self, frame: np.ndarray) -> MinimapLoc | None:
        """全局多尺度搜索，用于首次锁定。"""
        fh, fw = frame.shape[:2]
        # 小地图总在左上角；先按画面高度相对 1080 估一个基准尺度
        base = fh / 1080.0
        region = frame[: fh // 2, : fw // 2]

        # 粗搜：在缩小图上跑，快
        k = 0.3
        small = cv2.resize(region, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        best = (-1.0, base, (0, 0))
        for s in base * np.linspace(0.7, 1.4, 15):
            sc, loc = self._match(small, s * k)
            if sc > best[0]:
                best = (sc, s, loc)
        if best[0] < self.vote_score * 0.7:
            return None

        # 精搜：只在粗搜位置附近的小窗口里跑全分辨率
        _, s0, (cx, cy) = best
        th, tw = self.tpl.shape[:2]
        pad = int(12 * s0)
        x0, y0 = max(0, int(cx / k) - pad), max(0, int(cy / k) - pad)
        best_loc = None
        for s in s0 * np.linspace(0.96, 1.04, 5):
            w, h = int(round(tw * s)), int(round(th * s))
            sub = region[y0 : y0 + h + 2 * pad, x0 : x0 + w + 2 * pad]
            sc, (x, y) = self._match(sub, s)
            if best_loc is None or sc > best_loc.score:
                best_loc = MinimapLoc(x0 + x, y0 + y, w, h, float(s), sc)
        if best_loc is None or best_loc.score < self.vote_score:
            return None
        if self.color_agree(frame, best_loc) < self.min_color_agree:
            return None
        return best_loc

    def color_agree(self, frame: np.ndarray, loc: MinimapLoc) -> float:
        """地形像素和模板颜色接近的比例。真小地图 ≥0.7，误匹配（加载页、结算页）通常 <0.35。
        模板匹配只看纹理相关性，这一步补上颜色校验。"""
        crop = frame[loc.y : loc.y + loc.h, loc.x : loc.x + loc.w]
        if crop.shape[0] < 10 or crop.shape[1] < 10:
            return 0.0
        tpl, msk = self._tpl_at(loc.scale)
        h, w = min(crop.shape[0], tpl.shape[0]), min(crop.shape[1], tpl.shape[1])
        d = cv2.absdiff(crop[:h, :w], tpl[:h, :w]).max(axis=2)
        m = msk[:h, :w] > 0
        return float((d[m] < 40).mean()) if m.any() else 0.0

    def verify(self, frame: np.ndarray, loc: MinimapLoc, pad: int = 6) -> MinimapLoc | None:
        """在已锁定位置附近复核。返回微调后的位置；不可见（被遮挡/面板打开）返回 None。

        在半分辨率上匹配（快 4 倍），位置精度 ±1px，对点位检测足够。
        """
        k = 0.5
        x0, y0 = max(0, loc.x - pad), max(0, loc.y - pad)
        region = frame[y0 : loc.y + loc.h + pad, x0 : loc.x + loc.w + pad]
        small = cv2.resize(region, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        sc, (dx, dy) = self._match(small, loc.scale * k)
        if sc < self.keep_score - 0.05:
            return None
        cur = MinimapLoc(x0 + int(round(dx / k)), y0 + int(round(dy / k)), loc.w, loc.h, loc.scale, sc)
        # 纹理得分 + 颜色一致性联合判定（三个样本实测）：
        # 真小地图 ca 绝大多数 >0.6；面板、结算、技能全屏特效时 ca <0.3
        ca = self.color_agree(frame, cur)
        if sc >= self.keep_score and ca >= 0.45 or ca >= 0.6:
            return cur
        return None


class DotDetector:
    """头像圆环检测。

    对每种颜色掩码计算三个量：
    - ring：环带上同色像素占比（主信号）
    - outer：环外一圈同色占比（大面积色块、泛红画面会很高，扣分）
    - inner：环内同色占比（河道、实心特效会很高；真头像内部是肖像，扣分）
    - sectors：环带 8 个扇区里有几个被覆盖（技能波纹、信号只是半截弧，排除）
    """

    MAX_PER_SIDE = {"ally": 4, "enemy": 5, "self": 1}

    def __init__(self, colors: dict[str, HsvRange] | None = None,
                 min_score: float = 0.30, min_sectors: int = 5, outer_weight: float = 1.0,
                 inner_weight: float = 1.0, min_changed: float = 0.35):
        self.colors = colors or DEFAULT_COLORS
        self.min_score = min_score
        self.min_sectors = min_sectors
        self.outer_weight = outer_weight
        self.inner_weight = inner_weight
        self.min_changed = min_changed
        self._kernel_cache: dict[int, tuple[np.ndarray, np.ndarray, list[np.ndarray]]] = {}

    def _kernels(self, r: float):
        key = int(round(r * 4))
        if key not in self._kernel_cache:
            u = r / TPL_RING_R
            n = int(np.ceil(r + 7 * u)) + 1
            yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
            d = np.hypot(xx, yy)
            ang = np.arctan2(yy, xx)
            ring = (d >= r - 3 * u) & (d <= r + 1.5 * u)
            outer = (d >= r + 3.5 * u) & (d <= r + 6.5 * u)
            inner = d <= r - 6 * u
            sectors = []
            for k in range(8):
                lo = -np.pi + k * np.pi / 4
                sec = ring & (ang >= lo) & (ang < lo + np.pi / 4)
                sectors.append((sec / sec.sum()).astype(np.float32))
            self._kernel_cache[key] = (
                (ring / ring.sum()).astype(np.float32),
                (outer / outer.sum()).astype(np.float32),
                np.stack(sectors),
                (inner / inner.sum()).astype(np.float32),
            )
        return self._kernel_cache[key]

    def _sector_cover(self, m: np.ndarray, k_secs: np.ndarray, px: int, py: int) -> np.ndarray:
        """返回 8 个扇区各自的覆盖率。k_secs 形状 (8, kh, kw)。"""
        _, kh, kw = k_secs.shape
        y0, x0 = py - kh // 2, px - kw // 2
        patch = m[max(0, y0) : y0 + kh, max(0, x0) : x0 + kw]
        oy, ox = max(0, -y0), max(0, -x0)
        kk = k_secs[:, oy : oy + patch.shape[0], ox : ox + patch.shape[1]]
        return np.einsum("kij,ij->k", kk, patch)

    @staticmethod
    def _ring_green(g: np.ndarray, px: float, py: float, r: float) -> float:
        """以 (px,py) 为圆心、半径 1.05~1.35 倍头像半径的环带里，g 掩码为真的比例。"""
        R = int(r * 1.4) + 2
        x0, y0 = int(px) - R, int(py) - R
        yy, xx = np.mgrid[0 : 2 * R + 1, 0 : 2 * R + 1]
        band = (np.hypot(xx + x0 - px, yy + y0 - py) / r >= 1.05) & (np.hypot(xx + x0 - px, yy + y0 - py) / r <= 1.35)
        sub = np.zeros(band.shape, bool)
        ys0, xs0 = max(0, y0), max(0, x0)
        part = g[ys0 : y0 + 2 * R + 1, xs0 : x0 + 2 * R + 1]
        sub[ys0 - y0 : ys0 - y0 + part.shape[0], xs0 - x0 : xs0 - x0 + part.shape[1]] = part
        return float((sub & band).sum() / max(1, band.sum()))

    def detect(self, img: np.ndarray, scale: float,
               roi: tuple[int, int, int, int] | None = None,
               bg: np.ndarray | None = None) -> list[Dot]:
        """img 可以比小地图大一圈（边缘头像会被裁掉一半），roi=(x,y,w,h) 是小地图在 img 中的位置。
        输出坐标相对 roi 归一化，边缘头像可能略超出 [0,1]。
        bg 是缩放到 roi 尺寸的背景模板；给了就要求圆内与背景明显不同（排除泉水、基地等固定图案）。
        """
        if roi is None:
            roi = (0, 0, img.shape[1], img.shape[0])
        rx, ry, rw, rh = roi
        r = TPL_RING_R * scale
        k_ring, k_outer, k_secs, k_inner = self._kernels(r)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        diff = None
        if bg is not None:
            diff = np.zeros(img.shape[:2], np.float32)
            sub = img[ry : ry + rh, rx : rx + rw]
            d = cv2.absdiff(sub, bg[: sub.shape[0], : sub.shape[1]]).max(axis=2)
            diff[ry : ry + d.shape[0], rx : rx + d.shape[1]] = (d > 40).astype(np.float32)
            # roi 外没有背景可比，视为不同
            diff[:ry, :] = 1; diff[ry + rh :, :] = 1; diff[:, :rx] = 1; diff[:, rx + rw :] = 1
            k_disk = (k_inner > 0).astype(np.float32)
            k_disk /= k_disk.sum()
            changed = cv2.filter2D(diff, -1, k_disk, borderType=cv2.BORDER_CONSTANT)
        masks = {side: (rng.mask(hsv) > 0).astype(np.float32) for side, rng in self.colors.items()}
        # 各阵营掩码叠成多通道一起卷积，比逐个 filter2D 快一倍
        sides = list(masks)
        stack = cv2.merge([masks[k] for k in sides])
        conv = {
            name: cv2.split(cv2.filter2D(stack, -1, k, borderType=cv2.BORDER_CONSTANT))
            for name, k in (("ring", k_ring), ("outer", k_outer), ("inner", k_inner))
        }
        # 重叠头像圆心最近约 0.7R
        min_dist = 0.7 * r
        dots: list[Dot] = []
        for side, m in masks.items():
            if m.sum() < 2 * np.pi * r * 0.3:
                continue
            others = np.clip(sum(v for k, v in masks.items() if k != side), 0, 1)
            si = sides.index(side)
            ring, outer, inner = conv["ring"][si], conv["outer"][si], conv["inner"][si]
            # 圈外、圈内同色都扣分：河道、大片特效是实心色块，头像内部是肖像
            # 圈内扣分只针对几乎实心的情况：红衣/蓝衣英雄的头像本身就有大量同色
            inner_pen = np.clip((inner - 0.75) / 0.25, 0, 1)
            score = ring - self.outer_weight * outer - self.inner_weight * inner_pen
            cand = np.argwhere(score >= self.min_score * 0.6)
            if len(cand) == 0:
                continue
            order = np.argsort(-score[cand[:, 0], cand[:, 1]])
            picked: list[tuple[int, int, float]] = []
            limit = self.MAX_PER_SIDE.get(side, 5)
            # 已选中头像的环带从掩码里擦掉，相邻候选只能靠剩下的像素证明自己（防止一个头像检出两次）
            m_left = m.copy()
            for idx in order:
                py, px = cand[idx]
                if diff is not None and changed[py, px] < self.min_changed:
                    continue
                if any((px - qx) ** 2 + (py - qy) ** 2 < min_dist ** 2 for qx, qy, _ in picked):
                    continue
                near_pick = any((px - qx) ** 2 + (py - qy) ** 2 < (2.2 * r) ** 2 for qx, qy, _ in picked)
                mm_ = m_left if near_pick else m
                own = self._sector_cover(mm_, k_secs, px, py) >= 0.25
                n_own = int(own.sum())
                sc = float(score[py, px])
                if near_pick:
                    # 与已选头像重叠：至少一半扇区要有独立证据
                    if n_own < 4 or sc < self.min_score:
                        continue
                elif not (n_own >= self.min_sectors and sc >= self.min_score):
                    # 部分被别的阵营头像盖住：缺的扇区由其它阵营颜色补上才算
                    oth = (self._sector_cover(others, k_secs, px, py) >= 0.25) & ~own
                    if not (n_own >= 3 and n_own + int(oth.sum()) >= 6 and sc >= self.min_score * 0.6):
                        continue
                picked.append((int(px), int(py), sc))
                cv2.circle(m_left, (int(px), int(py)), int(round(r)), 0, thickness=max(2, int(4.5 * r / TPL_RING_R)))
                if len(picked) >= limit:
                    break
            for px, py, sc in picked:
                dots.append(Dot(side, (px - rx) / rw, (py - ry) / rh, sc))
        # 自己的头像是蓝环 + 外侧一段细绿弧（位置会变、常被遮挡），单帧不可靠。
        # 这里只记录外圈绿色占比，由跟踪器按轨迹累积后判断谁是自己
        gstrict = cv2.inRange(hsv, (55, 70, 100), (90, 255, 255)) > 0
        for d in dots:
            if d.side in ("ally", "self"):
                d.green = self._ring_green(gstrict, d.x * rw + rx, d.y * rh + ry, r)
        return dots


@dataclass
class MinimapResult:
    loc: MinimapLoc | None      # 锁定位置（不可见时仍保留上次位置）
    visible: bool               # 本帧小地图是否可见；不可见时 dots 为空
    dots: list[Dot]
    crop: np.ndarray | None


class MinimapRecognizer:
    """定位 + 检测。

    未锁定时每 search_every 秒全局搜一次；锁定后每帧在原位附近复核。
    连续 relock_after 秒不可见则放弃锁定、重新全局搜索（可能换了分辨率或投屏缩放）。
    """

    def __init__(self, search_every: float = 1.0, relock_after: float = 10.0, votes_needed: int = 3,
                 recheck_every: float = 10.0):
        self.locator = MinimapLocator()
        self.detector = DotDetector()
        self.loc: MinimapLoc | None = None
        self._bg_cache: tuple[tuple[int, int], np.ndarray] | None = None
        self.search_every = search_every
        self.relock_after = relock_after
        self._last_search = -1e9
        self._last_seen = -1e9
        self.votes_needed = votes_needed
        self._votes: list[MinimapLoc] = []
        # 锁定后也定期全局搜一次：防止开局在加载页锁错位置后一直错下去
        self.recheck_every = recheck_every
        self._last_recheck = -1e9
        self._alt_votes: list[MinimapLoc] = []

    def process(self, frame: np.ndarray, t: float) -> MinimapResult:
        if self.loc is not None and t - self._last_seen > self.relock_after:
            self.loc = None
        if self.loc is None:
            if t - self._last_search < self.search_every:
                return MinimapResult(None, False, [], None)
            self._last_search = t
            self.loc = self._try_lock(self.locator.search(frame))
            if self.loc is None:
                return MinimapResult(None, False, [], None)
            self._last_seen = t

        if t - self._last_recheck >= self.recheck_every:
            self._last_recheck = t
            self._recheck(frame)
        cur = self.locator.verify(frame, self.loc)
        if cur is None:
            return MinimapResult(self.loc, False, [], None)
        self.loc = cur
        self._last_seen = t
        mm = frame[cur.y : cur.y + cur.h, cur.x : cur.x + cur.w]
        # 向外扩一圈检测，地图边缘的头像有一半在小地图框外
        pad = int(TPL_RING_R * cur.scale * 1.2)
        x0, y0 = max(0, cur.x - pad), max(0, cur.y - pad)
        x1 = min(frame.shape[1], cur.x + cur.w + pad)
        y1 = min(frame.shape[0], cur.y + cur.h + pad)
        big = frame[y0:y1, x0:x1]
        if self._bg_cache is None or self._bg_cache[0] != (cur.w, cur.h):
            bg = cv2.resize(self.locator.tpl, (cur.w, cur.h), interpolation=cv2.INTER_AREA)
            self._bg_cache = ((cur.w, cur.h), bg)
        dots = self.detector.detect(big, cur.scale, roi=(cur.x - x0, cur.y - y0, cur.w, cur.h),
                                    bg=self._bg_cache[1])
        return MinimapResult(cur, True, dots, mm)

    def _recheck(self, frame: np.ndarray) -> None:
        """全局搜索结果和当前锁定明显不同、且得分更高时，连续两次一致才换位置。"""
        cand = self.locator.search(frame)
        cur = self.loc
        if cand is None or cur is None:
            return
        if abs(cand.x - cur.x) <= 6 and abs(cand.y - cur.y) <= 6 and abs(cand.scale - cur.scale) < 0.05:
            self._alt_votes.clear()
            return
        here = self.locator.verify(frame, cur)
        if here is not None and cand.score < here.score + 0.1:
            self._alt_votes.clear()
            return
        same = [v for v in self._alt_votes
                if abs(v.x - cand.x) <= 6 and abs(v.y - cand.y) <= 6 and abs(v.scale - cand.scale) < 0.05]
        self._alt_votes = same + [cand]
        if len(self._alt_votes) >= 2:
            self._alt_votes.clear()
            self.loc = cand

    def _try_lock(self, cand: MinimapLoc | None) -> MinimapLoc | None:
        if cand is None:
            self._votes.clear()
            return None
        if cand.score >= self.locator.lock_score:
            self._votes.clear()
            return cand
        same = [v for v in self._votes
                if abs(v.x - cand.x) <= 4 and abs(v.y - cand.y) <= 4 and abs(v.scale - cand.scale) < 0.03]
        self._votes = same + [cand]
        if len(self._votes) >= self.votes_needed:
            self._votes.clear()
            return cand
        return None
