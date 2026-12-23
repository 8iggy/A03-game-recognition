"""跟踪层离线评估：按 10fps 回放视频，统计轨迹数量、确认/消失事件、ID 切换频率。

用法: python -m tools.eval_tracker samples/match01.mp4 [--fps 10] [--start 0] [--dur 0] [--dump out.mp4]
--dump 会输出带标注的小地图视频，人工检查用。
"""
import argparse
import time
from collections import Counter

import cv2
import numpy as np

from recog.minimap import MinimapRecognizer
from state.events import EventStream
from state.tracker import Tracker

COLORS = {"ally": (255, 200, 0), "enemy": (0, 0, 255), "self": (0, 255, 0)}


def draw_tracks(mm, tracks, scale):
    o = mm.copy()
    h, w = o.shape[:2]
    r = int(17 * scale)
    for tr in tracks:
        p = (int(tr.x * w), int(tr.y * h))
        c = COLORS[tr.side]
        if tr.status == "tentative":
            cv2.circle(o, p, 3, c, -1)
        elif tr.status == "missing":
            cv2.circle(o, p, r, (128, 128, 128), 1)
            cv2.putText(o, f"{tr.missing_for:.0f}", (p[0] - 6, p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        else:
            cv2.circle(o, p, r, c, 2 if tr.status == "confirmed" else 1)
            cv2.putText(o, str(tr.id), (p[0] - 5, p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--dur", type=float, default=0)
    ap.add_argument("--dump")
    a = ap.parse_args()

    if "_tl" in a.video:
        # 开发加速用的左上角裁剪视频（见 tools/fastclip.py）
        from tools.fastclip import frames as fc_frames
        src = fc_frames(a.video, step=max(1, round(10 / a.fps)))
    else:
        src = None
    cap = cv2.VideoCapture(a.video)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(vfps / a.fps))
    if a.start and src is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * vfps))
    i = int(a.start * vfps)
    rec = MinimapRecognizer()
    ev = EventStream(maxlen=100000)
    trk = Tracker(ev)
    writer = None
    conf_counts, n = [], 0
    t_rec, t_trk = [], []
    while True:
        if src is not None:
            nxt = next(src, None)
            if nxt is None:
                break
            t, f = nxt
            i = int(t * vfps)
            if t < a.start:
                continue
        else:
            for _ in range(step - 1):
                cap.grab()
            ok, f = cap.read()
            if not ok:
                break
            i += step
            t = i / vfps
        if a.dur and t > a.start + a.dur:
            break
        t0 = time.perf_counter()
        r = rec.process(f, t)
        t1 = time.perf_counter()
        trk.update(t, r.dots, r.visible)
        t2 = time.perf_counter()
        t_rec.append(t1 - t0)
        t_trk.append(t2 - t1)
        if r.visible:
            n += 1
            conf_counts.append(sum(1 for tr in trk.tracks if tr.visible or tr.status == "missing"))
            if a.dump:
                o = draw_tracks(r.crop, trk.tracks, r.loc.scale)
                o = cv2.resize(o, (544, 576))
                cv2.putText(o, f"{t:.1f}s", (8, 570), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                if writer is None:
                    writer = cv2.VideoWriter(a.dump, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (544, 576))
                writer.write(o)
    if writer:
        writer.release()

    kinds = Counter(e.kind for e in ev.events)
    dur = (i / vfps - a.start) / 60
    print(f"时长 {dur:.1f} 分钟，可见帧 {n}")
    print("事件:", dict(kinds))
    print(f"每分钟: 确认 {kinds['track_confirmed']/dur:.1f}，消失 {kinds['track_missing']/dur:.1f}，重获 {kinds['track_reacquired']/dur:.1f}")
    print("轨迹数(确认+消失)分布:", dict(Counter(conf_counts)))
    re = [e.data["missing_for"] for e in ev.events if e.kind == "track_reacquired"]
    if re:
        print("重获时消失时长 分位 50/90:", np.percentile(re, [50, 90]).round(1))
    print(f"耗时: 识别 p50 {np.percentile(t_rec,50)*1000:.1f}ms，跟踪 p50 {np.percentile(t_trk,50)*1000:.2f}ms")


if __name__ == "__main__":
    main()
