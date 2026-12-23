"""实时管线冒烟测试：原速回放 N 秒，统计处理帧率。

用法: python -m tools.bench_realtime samples/match02.mp4 <起点秒> <测试秒数>
"""
import sys, time
from PySide6.QtCore import QCoreApplication, QTimer, Qt
from capture.source import VideoFileSource
from main import Pipeline
app = QCoreApplication([])
src = VideoFileSource(sys.argv[1], start=float(sys.argv[2]), realtime=True, step=3)
pipe = Pipeline(src)
n = {"f": 0, "vis": 0, "last": None}
def on(st):
    if st is None: return
    n["f"] += 1; n["vis"] += st.minimap_visible; n["last"] = st
pipe.updated.connect(on, Qt.QueuedConnection)
pipe.start(); t0 = time.monotonic()
def done():
    pipe.stop(); dt = time.monotonic() - t0
    print("帧率 %.1f  可见比 %.2f  轨迹数 %d" % (n["f"] / dt, n["vis"] / max(1, n["f"]), len(n["last"].tracks) if n["last"] else 0))
    app.quit()
QTimer.singleShot(int(float(sys.argv[3]) * 1000), done)
app.exec()
