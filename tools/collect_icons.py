"""采样小地图头像，供手动命名成模板（P1）。

    python tools/collect_icons.py samples/match01.mp4 --out assets/icon_samples/match01

每隔 --every 秒把已确认轨迹的头像内部裁图存成 <side>_<id>_<t>.png。
之后挑清晰的图重命名为 assets/hero_icons/<英雄名>.png，下次对局即可自动匹配。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from capture.source import VideoFileSource  # noqa: E402
from recog.hero_icons import crop_icon  # noqa: E402
from recog.minimap import MinimapRecognizer  # noqa: E402
from state.tracker import Tracker  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="采样小地图头像")
    ap.add_argument("source", help="视频文件路径")
    ap.add_argument("--out", default=str(ROOT / "assets" / "icon_samples"))
    ap.add_argument("--every", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--start", type=float, default=0.0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = VideoFileSource(a.source, start=a.start, realtime=False)
    rec = MinimapRecognizer()
    tracker = Tracker()
    next_save = 0.0
    saved = 0
    try:
        for fr in src.frames():
            res = rec.process(fr.image, fr.t)
            tracker.update(fr.t, res.dots, res.visible)
            if not res.visible or fr.t < next_save:
                continue
            next_save = fr.t + a.every
            for tr in tracker.tracks:
                if tr.status != "confirmed":
                    continue
                crop = crop_icon(fr.image, res.loc, tr.x, tr.y)
                if crop is None:
                    continue
                name = f"{tr.side}_{tr.id}_{fr.t:07.1f}.png"
                ok, buf = cv2.imencode(".png", crop)
                if ok:
                    buf.tofile(str(out / name))
                    saved += 1
            if saved >= a.limit:
                break
    finally:
        src.close()
    print(f"已保存 {saved} 张头像到 {out}")
    print("挑清晰的图重命名为 assets/hero_icons/<英雄名>.png 即可启用自动匹配。")


if __name__ == "__main__":
    main()
