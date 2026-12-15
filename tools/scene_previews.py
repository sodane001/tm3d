"""「空と光」の見本を、地図と同じ描画エンジンで撮影する（OpenGL 3.3）。"""
import argparse
import os
from pathlib import Path
import sys

import moderngl
from PIL import Image
from PySide6.QtGui import QFontDatabase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import renderer  # noqa: E402
from sapporo_scenes import SCENES, STREET_KEYS  # noqa: E402
from tm3d_app import QApplication, clock_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map", type=Path, default=ROOT / "maps" / "sapporo_station.tm3d")
    ap.add_argument("--output", type=Path, default=ROOT / "native" / "data" / "scenes")
    ap.add_argument("--stills", type=Path, help="大きな PNG も保存するフォルダー")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stills:
        args.stills.mkdir(parents=True, exist_ok=True)

    app = QApplication([])
    font = Path(os.environ.get("WINDIR","C:/Windows")) / "Fonts" / "consolab.ttf"
    if font.is_file():
        QFontDatabase.addApplicationFont(str(font))
    ctx = moderngl.create_standalone_context(require=330)
    r = renderer.Renderer(ctx)
    r.make_clock_texture = clock_image
    r.set_quality(3)
    r.set_shader(4)
    r.draw_dist = 0.
    prepared = renderer.prepare(str(args.map), compress=r.compress_ok)
    streets = bool(prepared.meta.get("sapporo_streets"))
    r.load(prepared)
    del prepared
    if not r.sapporo:
        raise ValueError("札幌の地図を指定してください")
    screen = ctx.texture((1280,800), 4)
    screen.repeat_x = screen.repeat_y = False
    fb = ctx.framebuffer([screen])
    thumb = ctx.simple_framebuffer((320,200))
    program = ctx.program(vertex_shader=renderer.shaders.postVS, fragment_shader="""#version 330 core
        in vec2 vUv;
        uniform sampler2D frame;
        out vec4 o;
        void main() { o = textureLod(frame, vec2(vUv.x,1.-vUv.y),2.); }
    """)
    vao = ctx.vertex_array(program, [])
    for s in SCENES:
        if s.key in STREET_KEYS and not streets:
            continue
        s.apply(r)
        r.frame(fb, *fb.size, 0., time_s=s.preview_time)
        if args.stills:
            still = Image.frombytes("RGB",fb.size,fb.read(),"raw","RGB",0,-1)
            still.save(args.stills / f"{s.key}.png")
        thumb.use()
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        screen.build_mipmaps(max_level=2)
        screen.use(0)
        vao.render(moderngl.TRIANGLES, vertices=3)
        Image.frombytes("RGB",thumb.size,thumb.read()).save(args.output / f"{s.key}.jpg",quality=94,subsampling=0)
        error = ctx.error
        if error != "GL_NO_ERROR":
            raise RuntimeError(error)
        print(s.key,s.title)
    r.dispose_map()
    app.quit()


if __name__ == "__main__":
    main()
