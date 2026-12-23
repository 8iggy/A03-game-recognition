"""小地图检测离线评估：跑一遍视频，统计点数分布，导出点数最多的几帧供人工检查。

用法: python -m tools.eval_minimap samples/match01.mp4 [--step 15] [--out samples/frames/worst.png]
"""
import argparse
import time

import cv2
import numpy as np

from recog.minimap import MinimapRecognizer

COLORS = {"ally": (255, 255, 0), "enemy": (0, 0, 255), "self": (0, 255, 0)}


def draw(mm, dots, r):
    o = mm.copy()
    h, w = o.shape[:2]
    for d in dots:
        cv2.circle(o, (int(d.x * w), int(d.y * h)), int(r), COLORS[d.side], 1)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--step", type=int, default=15)
    ap.add_argument("--out", default="samples/frames/worst.png")
    ap.add_argument("--top", type=int, default=4)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    rec = MinimapRecognizer()
    i, tot, vis, cnt, times, worst = 0, 0, 0, [], [], []
    while True:
        for _ in range(a.step - 1):
            cap.grab()
        ok, f = cap.read()
        if not ok:
            break
        i += a.step
        t0 = time.perf_counter()
        r = rec.process(f, i / fps)
        times.append(time.perf_counter() - t0)
        tot += 1
        if not r.visible:
            continue
        vis += 1
        cnt.append(len(r.dots))
        worst.append((len(r.dots), i, r))
        worst.sort(key=lambda x: -x[0])
        worst = [(n, j, rr if k < a.top else None) for k, (n, j, rr) in enumerate(worst)][: a.top]
        if worst[-1][2] is None:
            worst = worst[:-1]
        # 保留 crop 的拷贝
        for k, (n, j, rr) in enumerate(worst):
            if rr is r:
                rr.crop = r.crop.copy()

    print(f"可见 {vis}/{tot}，点数均值 {np.mean(cnt):.2f}")
    print("点数分布:", dict(enumerate(np.bincount(cnt).tolist())))
    print(f"耗时 p50 {np.percentile(times, 50)*1000:.1f}ms  p95 {np.percentile(times, 95)*1000:.1f}ms")
    ims = []
    for n, j, rr in worst:
        print(f"  帧 {j} ({j/fps:.0f}s): {n} 个点", {s: sum(d.side == s for d in rr.dots) for s in COLORS})
        ims.append(draw(rr.crop, rr.dots, 17 * rr.loc.scale))
    if ims:
        hmax = max(im.shape[0] for im in ims)
        ims = [cv2.copyMakeBorder(im, 0, hmax - im.shape[0], 0, 4, cv2.BORDER_CONSTANT) for im in ims]
        cv2.imwrite(a.out, cv2.resize(np.hstack(ims), None, fx=1.5, fy=1.5))
        print("已导出", a.out)


if __name__ == "__main__":
    main()
