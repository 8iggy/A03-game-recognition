"""副屏小窗。

布局：上方是小地图示意（事实层：实心点 = 当前看到的位置），
消失的英雄画灰色虚线圈 + 计时（推断层：可达范围，虚线 + 半透明，和事实层区分开）。
下方一行文字汇总消失情况。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from infer.reach import heat as reach_heat
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

# 可达圈用典型移速（实测 90 分位约 0.08 小地图宽度/秒），不用跟踪门限的上限
REACH_SPEED = 0.08
REACH_MAX_T = 30.0

SIDE_COLOR = {
    "ally": QColor(70, 170, 255),
    "self": QColor(80, 230, 110),
    "enemy": QColor(255, 70, 70),
}
SIDE_NAME = {"ally": "友", "self": "我", "enemy": "敌"}


@dataclass
class TrackView:
    id: int
    side: str
    x: float
    y: float
    status: str
    missing_for: float
    hero: str = ""          # 头像模板匹配/手动绑定得到的英雄名；空 = 未知


@dataclass
class ViewState:
    t: float = 0.0
    minimap_visible: bool = False
    locked: bool = False
    tracks: list[TrackView] = field(default_factory=list)
    fps: float = 0.0
    note: str = ""
    roster: dict | None = None      # {("blue",0): "关羽", ...}，加载页识别结果
    heat: np.ndarray | None = None   # (48,48,4) RGBA，消失热力图底图
    lanes: str = ""                  # 兵线三档摘要
    jungle: str = ""                 # 敌方最后出现在哪片野区
    comp: str = ""                   # 阵容结构摘要
    comp_detail: str = ""            # 胜负手 / 关键风险
    matchup: str = ""                # 对位克制（敌方克制我方）
    build: str = ""                  # 针对性出装建议
    top_gold: str = ""               # 顶部经济差（我方视角，带正负号）
    alerts: list[tuple[str, str]] = field(default_factory=list)  # (level, text)
    draft: str = ""                  # BP 推断摘要


class MinimapView(QWidget):
    MAP_PX = 300          # 小地图示意边长
    FOOTER = 250

    def __init__(self, bg_path: str | None = None, parent=None):
        super().__init__(parent)
        self.state = ViewState()
        self.setWindowTitle("wzry_assist")
        self.setMinimumSize(self.MAP_PX, self.MAP_PX + self.FOOTER)
        self.resize(self.MAP_PX + 20, self.MAP_PX + self.FOOTER + 20)
        self.setStyleSheet("background:#111;")
        self._bg: QPixmap | None = None
        if bg_path:
            img = cv2.imread(bg_path)
            if img is not None:
                # 背景压暗，让点更醒目
                img = (img.astype(np.float32) * 0.45).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, w = img.shape[:2]
                self._bg = QPixmap.fromImage(QImage(img.data, w, h, 3 * w, QImage.Format_RGB888).copy())

    def set_state(self, st: ViewState) -> None:
        self.state = st
        self.update()

    # ------------------------------------------------------------------
    def _map_rect(self) -> QRectF:
        side = min(self.width(), self.height() - self.FOOTER) - 8
        return QRectF((self.width() - side) / 2, 4, side, side)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self._map_rect()
        st = self.state

        if self._bg:
            p.drawPixmap(r.toRect(), self._bg)
        else:
            p.fillRect(r, QColor(30, 34, 40))
        p.setPen(QPen(QColor(90, 90, 90), 1))
        p.drawRect(r)

        def to_px(x, y):
            return QPointF(r.left() + x * r.width(), r.top() + y * r.height())

        icon_r = r.width() * 0.045

        # 推断层底图：消失热力图（半透明，画在所有点下面）
        if st.heat is not None:
            hh, ww = st.heat.shape[:2]
            img = QImage(st.heat.data, ww, hh, 4 * ww, QImage.Format_RGBA8888).copy()
            p.save()
            p.setClipRect(r)
            p.drawPixmap(r.toRect(), QPixmap.fromImage(img))
            p.restore()

        # 推断层：消失英雄的可达范围（虚线、半透明），先画在底下。
        # 只画敌方；超过 REACH_MAX_T 秒圈已覆盖大半张图，没有信息量，不画
        p.save()
        p.setClipRect(r)
        for tv in st.tracks:
            if tv.status != "missing" or tv.side != "enemy" or tv.missing_for > REACH_MAX_T:
                continue
            c = QColor(SIDE_COLOR[tv.side])
            reach = REACH_SPEED * tv.missing_for
            c.setAlpha(90)
            pen = QPen(c, 1, Qt.DashLine)
            p.setPen(pen)
            fill = QColor(c)
            fill.setAlpha(18)
            p.setBrush(QBrush(fill))
            p.drawEllipse(to_px(tv.x, tv.y), reach * r.width(), reach * r.height())
        p.restore()

        # 消失位置标记 + 计时
        p.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        for tv in st.tracks:
            if tv.status != "missing":
                continue
            c = QColor(SIDE_COLOR[tv.side])
            c.setAlpha(150)
            p.setPen(QPen(c, 1.5, Qt.DotLine))
            p.setBrush(Qt.NoBrush)
            pt = to_px(tv.x, tv.y)
            p.drawEllipse(pt, icon_r, icon_r)
            p.setPen(QColor(230, 230, 230))
            p.drawText(QRectF(pt.x() - 20, pt.y() - 8, 40, 16), Qt.AlignCenter, f"{tv.missing_for:.0f}s")

        # 事实层：当前看到的位置（实心）
        for tv in st.tracks:
            if tv.status not in ("confirmed", "occluded", "coasting"):
                continue
            c = QColor(SIDE_COLOR[tv.side])
            if tv.status == "coasting":
                c.setAlpha(140)
            p.setPen(QPen(QColor(255, 255, 255, 200), 1.5))
            p.setBrush(QBrush(c))
            p.drawEllipse(to_px(tv.x, tv.y), icon_r * 0.75, icon_r * 0.75)
            if tv.hero:
                pt = to_px(tv.x, tv.y)
                p.setPen(QColor(235, 235, 235))
                p.setFont(QFont("Microsoft YaHei", 7))
                p.drawText(QRectF(pt.x() - 22, pt.y() - icon_r - 12, 44, 12),
                           Qt.AlignCenter, tv.hero)

        if not st.minimap_visible:
            p.fillRect(r, QColor(0, 0, 0, 120))
            p.setPen(QColor(200, 200, 200))
            p.setFont(QFont("Microsoft YaHei", 11))
            msg = "小地图不可见（计时暂停）" if st.locked else "正在寻找小地图…"
            p.drawText(r, Qt.AlignCenter, msg)

        self._paint_footer(p, r)
        p.end()

    def _paint_footer(self, p: QPainter, r: QRectF) -> None:
        st = self.state
        y = r.bottom() + 5

        def line(text: str, color: tuple, size: int = 9, bold: bool = False) -> None:
            nonlocal y
            if not text:
                return
            p.setPen(QColor(*color))
            p.setFont(QFont("Microsoft YaHei", size, QFont.Bold if bold else QFont.Normal))
            p.drawText(QRectF(r.left(), y, r.width(), 18), Qt.AlignLeft | Qt.AlignVCenter, text)
            y += 18

        enemies = [tv for tv in st.tracks if tv.side == "enemy" and tv.status != "tentative"]
        seen = sum(1 for tv in enemies if tv.status != "missing")
        gone = sorted((tv.missing_for for tv in enemies if tv.status == "missing"), reverse=True)
        line1 = f"敌方可见 {seen}/5"
        if gone:
            line1 += "   消失: " + " ".join(f"{g:.0f}s" for g in gone[:5])
        line(line1, (235, 235, 235))

        tline = f"{_fmt_t(st.t)}   {st.fps:.0f} fps"
        if st.note:
            tline += "   " + st.note
        line(tline, (130, 130, 130))

        # 推断层：敌方消失者的区域概率（只陈述概率，不给指令）
        hint = []
        for tv in enemies:
            if tv.status != "missing" or tv.missing_for < 3:
                continue
            h = reach_heat(tv.x, tv.y, tv.missing_for, "enemy")
            if h is None:
                continue
            ranked = sorted(h.tiers.items(), key=lambda kv: -kv[1])
            if h.top:
                txt = f"{h.top} {h.top_p:.0%}"
            elif ranked[0][1] - ranked[1][1] >= 0.15:
                txt = f"{ranked[0][0]} {ranked[0][1]:.0%}"
            elif h.excluded:
                txt = "排除 " + "/".join(h.excluded[:2])
            else:
                continue   # 信号不足，不显示
            if h.recalled > 0:
                txt += f"（回城 {h.recalled:.0%}）"
            hint.append(f"{tv.missing_for:.0f}s {txt}")
        line("推断: " + "；".join(hint[:2]) if hint else "", (200, 170, 120))

        # 兵线是推算，野区和经济差是事实（敌方最后出现位置 / 顶部经济条）
        extra = []
        if st.lanes:
            extra.append("兵线 " + st.lanes)
        if st.jungle:
            extra.append("野区 " + st.jungle)
        if st.top_gold:
            extra.append("经济 " + st.top_gold)
        line("　".join(extra), (150, 170, 190), size=8)

        advice = []
        if st.comp:
            advice.append(st.comp)
        if st.build:
            advice.append("出装 " + st.build)
        line("｜".join(advice), (120, 150, 190), size=8)

        detail = []
        if st.comp_detail:
            detail.append(st.comp_detail)
        if st.matchup:
            detail.append("对位 " + st.matchup)
        line("｜".join(detail), (120, 150, 190), size=8)

        for level, text in st.alerts[:2]:
            line(text, (255, 90, 90) if level == "important" else (240, 200, 90),
                 size=8, bold=True)

        line(st.draft, (200, 170, 120), size=8)

        if st.roster:
            blue = " ".join(st.roster.get(("blue", i)) or "?" for i in range(5))
            red = " ".join(st.roster.get(("red", i)) or "?" for i in range(5))
            line(f"蓝 {blue}", (150, 170, 190), size=8)
            line(f"红 {red}", (150, 170, 190), size=8)


def _fmt_t(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"
