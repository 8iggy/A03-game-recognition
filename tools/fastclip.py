"""开发加速：只保留左上角的小视频，回放时贴回 1080p 画布。

制作: ffmpeg -i in.mp4 -vf "crop=480:400:0:40,fps=10" -an -c:v libx264 -crf 6 out_tl10.mp4
"""
import cv2
import numpy as np

CROP_X, CROP_Y = 0, 40


def frames(path, step=1, full=(1080, 1920)):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    canvas = np.zeros((*full, 3), np.uint8)
    i = 0
    while True:
        for _ in range(step - 1):
            if not cap.grab():
                return
            i += 1
        ok, f = cap.read()
        if not ok:
            return
        h, w = f.shape[:2]
        canvas[CROP_Y:CROP_Y + h, CROP_X:CROP_X + w] = f
        yield i / fps, canvas
        i += 1
