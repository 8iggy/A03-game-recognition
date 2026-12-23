"""采集层：把采集卡 / 投屏窗口 / 视频文件统一成 Frame 流。

上层只认 Frame，不关心画面来源。
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Iterator, Protocol

import cv2
import numpy as np


@dataclass
class Frame:
    t: float            # 秒。视频文件用媒体时间，实时源用单调时钟
    index: int          # 帧序号
    image: np.ndarray   # BGR, uint8


class FrameSource(Protocol):
    def frames(self) -> Iterator[Frame]: ...
    def close(self) -> None: ...


class VideoFileSource:
    """视频文件回放。realtime=True 时按 speed 倍速播放，否则尽快读完。

    实时回放跟不上时会跳帧（只 grab 不解码），保证时间轴和真实对局一致。
    """

    def __init__(self, path: str, start: float = 0.0, realtime: bool = True, step: int = 1,
                 speed: float = 1.0):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"打不开视频: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.realtime = realtime
        self.step = max(1, step)
        self.speed = max(0.1, speed)
        if start > 0:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        self._stop = False

    def frames(self) -> Iterator[Frame]:
        t0_wall = None
        idx = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        while not self._stop:
            # step>1 时跳帧：grab 不解码，比 read 快
            for _ in range(self.step - 1):
                self.cap.grab()
                idx += 1
            ok, img = self.cap.read()
            if not ok:
                break
            t = idx / self.fps
            idx += 1
            if self.realtime:
                if t0_wall is None:
                    t0_wall = time.monotonic() - t / self.speed
                lag = (t0_wall + t / self.speed) - time.monotonic()
                if lag > 0:
                    time.sleep(lag)
                else:
                    # 落后了：跳过若干帧追上
                    behind = int(-lag * self.speed * self.fps)
                    for _ in range(behind):
                        if not self.cap.grab():
                            break
                        idx += 1
            yield Frame(t, idx - 1, img)
        self.cap.release()

    def close(self) -> None:
        # 只置标志，由读帧线程自己释放；跨线程 release 会让正在进行的 read 崩溃
        self._stop = True


class CameraSource:
    """采集卡（UVC 设备）。"""

    def __init__(self, device: int = 0, width: int = 1920, height: int = 1080):
        self.cap = cv2.VideoCapture(device, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise IOError(f"打不开采集设备: {device}")
        self._stop = False

    def frames(self) -> Iterator[Frame]:
        t0 = time.monotonic()
        idx = 0
        while not self._stop:
            ok, img = self.cap.read()
            if not ok:
                break
            yield Frame(time.monotonic() - t0, idx, img)
            idx += 1
        self.cap.release()

    def close(self) -> None:
        self._stop = True


class WindowSource:
    """截取投屏窗口（Windows Graphics Capture，只读屏，不注入）。

    window_name 是窗口标题，例如投屏软件的窗口名。
    """

    def __init__(self, window_name: str):
        from windows_capture import WindowsCapture  # 延迟导入，非 Windows 环境不影响回放

        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._cap = WindowsCapture(cursor_capture=False, draw_border=False, window_name=window_name)

        @self._cap.event
        def on_frame_arrived(frame, control):
            if self._stop.is_set():
                control.stop()
                return
            img = cv2.cvtColor(frame.frame_buffer, cv2.COLOR_BGRA2BGR)
            # 只保留最新帧，处理不过来就丢旧帧
            if self._q.full():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass
            self._q.put(img)

        @self._cap.event
        def on_closed():
            self._stop.set()

        self._control = self._cap.start_free_threaded()

    def frames(self) -> Iterator[Frame]:
        t0 = time.monotonic()
        idx = 0
        while not self._stop.is_set():
            try:
                img = self._q.get(timeout=1.0)
            except queue.Empty:
                continue
            yield Frame(time.monotonic() - t0, idx, img)
            idx += 1

    def close(self) -> None:
        self._stop.set()
        try:
            self._control.stop()
        except Exception:
            pass


def open_source(spec: str, **kw) -> FrameSource:
    """按字符串打开视频源：
    - "video:<path>" 或直接给文件路径
    - "cam:<index>"
    - "window:<窗口标题>"
    """
    if spec.startswith("cam:"):
        return CameraSource(int(spec[4:]))
    if spec.startswith("window:"):
        return WindowSource(spec[7:])
    if spec.startswith("video:"):
        spec = spec[6:]
    return VideoFileSource(spec, **kw)
