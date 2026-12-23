"""多素材交叉评估：每个视频每 0.5 秒取一帧，统计锁定位置、可见率、各阵营点数分布。

用法: python -m tools.eval_samples samples/match01.mp4 samples/match02.mp4 ... [--max 600]
"""
import argparse
from collections import Counter

import cv2
import numpy as np

from recog.minimap import MinimapRecognizer


def run(path, max_n, every=0.5):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps * every)))
    # 均匀覆盖全片：帧数多就加大间隔
    if n // step > max_n:
        step = n // max_n
    rec = MinimapRecognizer(search_every=0)
    tot = vis = 0
    locks = Counter()
    c = {s: [] for s in ("ally", "enemy", "self")}
    i = 0
    while i < n and tot < max_n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        r = rec.process(f, i / fps)
        tot += 1
        if r.loc:
            locks[(r.loc.x // 8 * 8, r.loc.y // 8 * 8, r.loc.w)] += 1
        if r.visible:
            vis += 1
            for s in c:
                c[s].append(sum(d.side == s for d in r.dots))
        i += step
    print(f"== {path}")
    print(f"  可见 {vis}/{tot}  锁定位置 {dict(locks.most_common(4))}")
    if vis:
        print(f"  自己=1 {np.mean(np.array(c['self']) == 1):.2f}  "
              f"友方 {np.bincount(c['ally'], minlength=5).tolist()}  "
              f"敌方 {np.bincount(c['enemy'], minlength=6).tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--max", type=int, default=600)
    a = ap.parse_args()
    for v in a.videos:
        run(v, a.max)


if __name__ == "__main__":
    main()
