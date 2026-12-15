"""Reproducible Sapporo frame timings, using a standalone OpenGL window."""
import argparse
import os
from pathlib import Path
import statistics
import sys
import time

import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
sys.path.insert(0,str(ROOT/"native"))

from tm3d_app import QApplication, clock_image
from PySide6.QtGui import QFontDatabase
from sapporo_scenes import BY_KEY
import renderer


def sample(r,fb,scene,frames):
    """Compare total wall time and GPU time, with vsync disabled."""
    scene.apply(r)
    def draw(i):
        r.frame(fb,*fb.size,1./60.,time_s=scene.preview_time+i/60.)
    for i in range(8):
        draw(i-8)
    r.ctx.finish()
    queries = []
    start = time.perf_counter()
    for i in range(frames):
        with r.ctx.query(time=True) as q:
            draw(i)
        queries.append(q)
    r.ctx.finish()
    elapsed = time.perf_counter()-start
    ms = np.array([q.elapsed*1.e-6 for q in queries])
    if r.ctx.error!="GL_NO_ERROR" or not np.all(np.isfinite(ms)):
        raise RuntimeError(scene.key)
    return frames/elapsed,statistics.median(ms),np.percentile(ms,95)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width",type=int,default=1920)
    p.add_argument("--draw",type=int,default=0)
    p.add_argument("--frames",type=int,default=60)
    p.add_argument("--scenes",nargs="+",choices=tuple(BY_KEY),
                   default="sunset glass pond river rain fountain galaxy lunar".split())
    p.add_argument("--quality",nargs="+",type=int,choices=range(5),default=[2])
    p.add_argument("--shader",nargs="+",type=int,choices=(3,4),default=[4])
    args = p.parse_args()
    if args.frames<10 or not 320<=args.width<=3840 or args.draw<0:
        p.error("幅 320～3840、フレーム数 10 以上、描画距離 0 以上")
    app = QApplication([])
    font = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/"consolab.ttf"
    if font.is_file():
        QFontDatabase.addApplicationFont(str(font))
    ctx = moderngl.create_standalone_context(require=330)
    r = renderer.Renderer(ctx)
    r.make_clock_texture = clock_image
    r.draw_dist = args.draw
    fb = ctx.simple_framebuffer((args.width,round(args.width*9/16.)))
    print(ctx.info["GL_RENDERER"],fb.size,"draw",args.draw,"frames",args.frames,flush=True)
    try:
        start = time.perf_counter()
        def progress(message):
            if "テクスチャ" not in message:
                print(f"{time.perf_counter()-start:.2f}",message,flush=True)
        prepared = renderer.prepare(str(ROOT/"maps"/"sapporo_station.tm3d"),
                                      progress=progress,compress=r.compress_ok)
        loaded = time.perf_counter()
        r.load(prepared)
        ctx.finish()
        print(f"prepare {loaded-start:.2f} s, upload {time.perf_counter()-loaded:.2f} s",flush=True)
        for level in args.quality:
            r.set_quality(level)
            for shader in args.shader:
                r.set_shader(shader)
                print(f"quality {level}, shader {shader}, {r.render_size(*fb.size)}",flush=True)
                print("scene          fps  median_ms  p95_ms",flush=True)
                for key in args.scenes:
                    fps,med,tail = sample(r,fb,BY_KEY[key],args.frames)
                    print(f"{key:10}  {fps:6.1f}    {med:6.2f}  {tail:6.2f}",flush=True)
    finally:
        r.dispose_map()
        fb.release()
        app.quit()


if __name__=="__main__":
    main()
