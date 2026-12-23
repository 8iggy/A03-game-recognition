"""主程序：采集 → 识别 → 跟踪 → 副屏小窗。

用法：
    python main.py samples/match01.mp4              # 视频回放（原速）
    python main.py samples/match01.mp4 --start 240  # 从第 240 秒开始
    python main.py samples/match01.mp4 --speed 4    # 4 倍速回放
    python main.py window:投屏窗口标题                # 截投屏窗口
    python main.py cam:0                            # 采集卡
    python main.py window:xxx --record              # 同时录像到 recordings/

识别跑在工作线程，UI 线程只负责画。
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication

from capture.source import VideoFileSource, open_source
from recog.minimap import ASSETS, MinimapRecognizer
from recog.loading import LoadingRecognizer
from state.events import EventStream
from infer import heatmap as heatmap_mod
from infer.build import advice_text, advise
from infer.composition import analyze as analyze_comp, summary as comp_summary, detail as comp_detail
from infer.economy import EconomyAnalyst
from infer.jungle import JungleWatcher, summary as jungle_summary
from infer.lanes import LaneModel, summary as lane_summary
from infer.report import write_report
from recog.economy import EconomyRecognizer
from recog.bp import DraftRecognizer
from recog.top_economy import TopEconomyRecognizer, summary as top_gold_summary
from recog.hero_icons import HeroBinder, allowed_from_roster, parse_bind
from infer.draft import DraftExpert, DraftState, matchup_text, summary as draft_summary
from state.store import MatchRecorder, MatchStore
from state.tracker import Tracker
from ui.overlay import MinimapView, TrackView, ViewState

ROOT = Path(__file__).resolve().parent


class Pipeline(QObject):
    updated = Signal(object)

    def __init__(self, source, target_fps: float = 10.0, record: Path | None = None,
                 bind: dict[int, str] | None = None, report: bool = False):
        super().__init__()
        self.source = source
        self.target_fps = target_fps
        self.report = report
        self.rec = MinimapRecognizer()
        self.events = EventStream()
        self.roster: dict | None = None
        self.client = None
        self.loading = LoadingRecognizer(on_ready=self._on_roster, client=self.client)
        self.draft_rec = DraftRecognizer(on_ready=self._on_draft)
        self.expert = DraftExpert()
        self._draft = ""
        self.tracker = Tracker(self.events)
        self.binder = HeroBinder(client=self.client)
        if bind:
            self.binder.bind_manual(bind)
        self.economy = EconomyRecognizer()
        self.top_econ = TopEconomyRecognizer()
        self.analyst = EconomyAnalyst()
        self.lane_model = LaneModel()
        self.jungle = JungleWatcher()
        self.alerts: list[tuple[str, str]] = []
        self.hero_names: dict[int, str] = {}
        self._allowed: dict[str, set[str]] | None = None
        self._comp = ""
        self._comp_detail = ""
        self._matchup = ""
        self._build = ""
        self._top_gold = ""
        self.store = MatchStore(ROOT / "data" / "matches.db")
        self.recorder = MatchRecorder(self.store, source=str(getattr(source, "path", "live")))
        self.events.subscribe(self.recorder.on_event)
        self.record = record
        self._last_t = 0.0
        self._writer = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.recorder.start(self._last_t)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self.loading.stop()
        self.draft_rec.stop()
        self.source.close()
        self._thread.join(timeout=2)
        if self._writer is not None:
            self._writer.release()
        self.recorder.finish(self._last_t, self.roster)
        if self.report and self.recorder.match_id is not None:
            path = write_report(self.store, self.recorder.match_id, ROOT / "data" / "reports")
            if path is not None:
                print(f"复盘报告已保存：{path}")
        self.store.close()

    def _on_roster(self, roster: dict) -> None:
        self.roster = roster
        self._allowed = allowed_from_roster(roster)
        blue = [h for (side, _), h in roster.items() if side == "blue" and h and h != "?"]
        red = [h for (side, _), h in roster.items() if side == "red" and h and h != "?"]
        if red:
            rep = analyze_comp(red)
            self._comp = "敌阵容 " + comp_summary(rep)
            self._comp_detail = comp_detail(rep)
            self._build = advice_text(advise(red))
        if blue and red:
            st = DraftState(blue_picks=tuple(blue), red_picks=tuple(red))
            self._matchup = matchup_text(self.expert.matchups(st, side="blue"))
        self.events.emit(self._last_t, "roster", roster={f"{s}{i}": h for (s, i), h in roster.items()})

    def _on_draft(self, result) -> None:
        """BP 读完：敌方倾向 + 我方禁位建议，各一行。没读到任何槽位就不显示。"""
        if not any(v for v in result.slots.values()):
            self._draft = ""
            return
        try:
            st = result.state()
            parts = [draft_summary(self.expert.infer_pick(st, side="red"), with_responses=True),
                     draft_summary(self.expert.suggest_bans(st, side="blue"))]
            self._draft = "｜".join(p for p in parts if p)
            m = matchup_text(self.expert.matchups(st, side="blue"))
            if m:
                self._matchup = m
        except Exception:
            self._draft = ""
        self.events.emit(self._last_t, "draft", text=self._draft,
                         picks=result.picks, bans=result.bans)

    def _post(self, t: float, image, res) -> dict:
        """识别之后的所有推断层计算，返回要并进 ViewState 的字段。"""
        tracks = [tr for tr in self.tracker.tracks if tr.status != "tentative"]
        try:
            self.hero_names = self.binder.observe(image, res.loc, tracks, self._allowed)
        except Exception as e:                                  # 头像匹配失败不影响主链路
            self.hero_names = {}

        snap = self.economy.process(image, t, res.visible)
        if snap is not None:
            self.recorder.add_snapshot(snap)
            new = self.analyst.observe(snap)
            if new:
                self.alerts = [(a.level, a.text) for a in new][:2]
                for a in new:
                    self.events.emit(t, "economy_alert", key=a.key, level=a.level, text=a.text)

        econ = self.top_econ.process(image, t)
        if econ is not None:
            self._top_gold = top_gold_summary(econ)

        # 兵线时间基准是游戏内时间；投屏画面 t 从 0 起算，近似当作对局时间
        out = {
            "lanes": lane_summary(self.lane_model.at(t)),
            "jungle": jungle_summary(self.jungle.observe(t, tracks)),
            "comp": self._comp,
            "comp_detail": self._comp_detail,
            "matchup": self._matchup,
            "build": self._build,
            "top_gold": self._top_gold,
            "alerts": list(self.alerts),
        }
        grid = heatmap_mod.combine(tracks)
        if grid is not None:
            out["heat"] = heatmap_mod.rgba(grid)
        return out

    def _read(self, slot: list, ready: threading.Event):
        """读帧线程：解码 / 截屏和识别并行；只保留最新一帧，识别跟不上就丢旧帧。"""
        last_t = -1e9
        min_dt = 1.0 / self.target_fps
        for fr in self.source.frames():
            if self._stop.is_set():
                break
            if self.record is not None:
                self._write(fr.image)
            # 降到目标帧率处理；录像仍按原帧率写
            if fr.t - last_t < min_dt * 0.9:
                continue
            last_t = fr.t
            slot[0] = fr
            ready.set()
        slot[1] = True
        ready.set()

    def _run(self):
        times = deque(maxlen=30)
        slot: list = [None, False]      # [最新帧, 源已结束]
        ready = threading.Event()
        threading.Thread(target=self._read, args=(slot, ready), daemon=True).start()
        while not self._stop.is_set():
            ready.wait()
            ready.clear()
            fr, slot[0] = slot[0], None
            if fr is None:
                if slot[1]:
                    break
                continue
            res = self.rec.process(fr.image, fr.t)
            self._last_t = fr.t
            # 开局阶段小地图还没锁定：把帧交给后台加载页识别（读双方阵容）
            if not self.loading.done and res.loc is None:
                self.loading.offer(fr.image, fr.t)
            elif not self.loading.done and res.loc is not None:
                self.loading.finish()
            # BP 界面在加载页之前，同样只在小地图未锁定时投喂
            if not self.draft_rec.done and res.loc is None:
                self.draft_rec.offer(fr.image, fr.t)
            elif not self.draft_rec.done and res.loc is not None:
                self.draft_rec.finish()
            self.tracker.update(fr.t, res.dots, res.visible)
            extra = self._post(fr.t, fr.image, res)
            times.append(time.monotonic())
            span = times[-1] - times[0]
            fps = (len(times) - 1) / span if span > 0 else 0.0
            st = ViewState(
                t=fr.t,
                minimap_visible=res.visible,
                locked=res.loc is not None,
                fps=fps,
                roster=self.roster,
                draft=self._draft,
                tracks=[TrackView(tr.id, tr.side, tr.x, tr.y, tr.status, tr.missing_for,
                                  hero=self.hero_names.get(tr.id, ""))
                        for tr in self.tracker.tracks if tr.status != "tentative"],
                **extra,
            )
            self.updated.emit(st)
        self.updated.emit(None)

    def _write(self, img):
        if self._writer is None:
            self.record.parent.mkdir(parents=True, exist_ok=True)
            h, w = img.shape[:2]
            self._writer = cv2.VideoWriter(str(self.record), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        self._writer.write(img)


def main():
    ap = argparse.ArgumentParser(description="王者荣耀对局辅助（只读屏 + 只显示）")
    ap.add_argument("source", help="视频文件路径 / cam:<编号> / window:<窗口标题>")
    ap.add_argument("--start", type=float, default=0.0, help="视频回放起点（秒）")
    ap.add_argument("--speed", type=float, default=1.0, help="视频回放倍速")
    ap.add_argument("--fps", type=float, default=10.0, help="识别帧率")
    ap.add_argument("--record", action="store_true", help="同时录像到 recordings/")
    ap.add_argument("--report", action="store_true", help="退出时生成赛后复盘到 data/reports/")
    ap.add_argument("--bind", default="", help="手动绑定英雄，如 enemy#3=韩信,ally#1=关羽")
    ap.add_argument("--top", action="store_true", help="窗口置顶")
    a = ap.parse_args()
    try:
        bind = parse_bind(a.bind) if a.bind else None
    except ValueError as e:
        ap.error(str(e))

    spec = a.source
    if spec.startswith("cam:") or spec.startswith("window:"):
        src = open_source(spec)
    else:
        path = spec[6:] if spec.startswith("video:") else spec
        # 回放时多余的帧只 grab 不解码，省下 1080p 解码开销
        fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(fps * a.speed / a.fps))
        src = VideoFileSource(path, start=a.start, realtime=True, speed=a.speed, step=step)

    record = None
    if a.record:
        record = ROOT / "recordings" / f"{datetime.now():%Y%m%d_%H%M%S}.mp4"

    app = QApplication(sys.argv)
    view = MinimapView(str(ASSETS / "minimap_1080.png"))
    if a.top:
        view.setWindowFlag(Qt.WindowStaysOnTopHint, True)
    view.show()

    pipe = Pipeline(src, target_fps=a.fps, record=record, bind=bind, report=a.report)

    def on_update(st):
        if st is None:
            view.state.note = "回放结束"
            view.update()
            return
        view.set_state(st)

    pipe.updated.connect(on_update, Qt.QueuedConnection)
    pipe.start()
    app.aboutToQuit.connect(pipe.stop)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
