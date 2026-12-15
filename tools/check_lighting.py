"""実ファイルで画質・シェーダー・天気の切り替えを検査。OpenGL 3.3 が必要。

python tools/check_lighting.py --day --compare-map maps/hiroshima_peace_park.tm3d
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import sys

import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"native"))
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")

from PySide6.QtGui import QFontDatabase
from tm3d_app import QApplication, clock_image, star_labels
import renderer
import eclipses
import photograph
from sapporo_scenes import SCENES, BY_KEY


class TestView:
    def __init__(self, width):
        self.ctx = ctx = moderngl.create_standalone_context(require=330)
        print(ctx.info["GL_RENDERER"],ctx.info["GL_VERSION"])
        self.r = r = renderer.Renderer(ctx)
        r.make_clock_texture, r.make_star_labels = clock_image, star_labels
        r.draw_dist = 1450.
        self.fb = ctx.simple_framebuffer((width,round(width*10/16)))
        self.frames = 0
        self.tick = 13.5

    def check(self, label):
        err = self.ctx.error
        if err!="GL_NO_ERROR":
            raise RuntimeError(f"{label} {err} frame {self.frames}")

    def load(self,path):
        self.r.dispose_map()
        data = renderer.prepare(str(path),compress=self.r.compress_ok)
        self.r.load(data)
        self.check(path.name)
        # Renderer.sapporo は他地域でも使う「空と光」の有効フラグ。地図の判定には Prepared を使う。
        print(path.name,"sapporo =",data.sapporo,"sky =",data.sky)
        if self.r.sapporo != data.sky:
            raise ValueError("地図を切り替えた後の空と光の設定が一致しません")

    def draw(self, label, full=True, dt=0.):
        r = self.r
        info = f"{label} Q{r.quality} S{r.shader}"
        self.tick += 1./30.
        r.frame(self.fb,*self.fb.size,dt,time_s=self.tick)
        self.frames += 1
        self.check(info)
        if not r.targets:
            raise RuntimeError(info+" no render targets")
        if not full:
            return
        t = r.targets
        textures = [t["scene_tex"],t["norm_tex"]]
        if r.shader>=3:
            textures.append(t["wet_tex"])
            if r.sapporo:
                sky = r.atmosphere
                textures.append(sky.dome.textures[sky.dome.new])
                if r.prog_comp["uFlare"].value > .0:
                    textures.append(t["meter"][0])
                if sky.detail:
                    textures.append(sky.detail.textures[sky.detail.new])
        for tex in textures:
            values = np.frombuffer(tex.read(),np.float16)
            bad = values.size-np.isfinite(values).sum()
            if bad:
                raise ValueError(f"{info} texture={tex.glo} {tex.size}, invalid={bad}")
        final = np.frombuffer(self.fb.read(),dtype="u1")
        if np.ptp(final)<15:
            raise ValueError(f"{info} frame too flat")
        self.check(info+" readback")

    def map_view(self):
        pixels = self.r.render_topdown(100.,540.,330.,384)
        self.check("minimap")
        if np.ptp(np.frombuffer(pixels,dtype="u1"))<32:
            raise ValueError("blank minimap")

    def suite(self):
        r = self.r
        if not r.map.sapporo:
            raise ValueError("最初の地図に札幌を指定してください")
        self.map_view()
        for q in (0,1,3,4,2):
            r.set_quality(q)
            for s in (0,1,2,3,4):
                r.set_shader(s)
                for key in ("morning","rain","moon","snow"):
                    BY_KEY[key].apply(r)
                    self.draw(key)
            self.map_view()
            print("Q",q,"OK",self.frames)
        r.set_shader(3)
        for scene in SCENES:
            scene.apply(r)
            r.star_guide_enabled = scene.key in ("orion","galaxy")
            self.draw(scene.key)
        for key in ("annular","bloodmoon"):
            scene = BY_KEY[key]
            seq = eclipses.SEQUENCES[scene.day]
            scene.apply(r)
            for index in range(49):
                r.set_sky(scene.day,seq.minute(index/48.)/60.)
                self.draw(f"{key} {index}",full=index%6==0)
                if r.tracking!=seq.body:
                    raise RuntimeError(f"{key} lost track of {seq.body}")
            if seq.body=="moon" and not r.atmosphere.zoom_moon:
                raise RuntimeError("望遠用の月面データを読み込めませんでした")
        r.star_guide_enabled = False
        for key in ("sunset","river","rain","trail"):
            BY_KEY[key].apply(r)
            for flag in ("ground",5,9,4,1,11):
                prev = r.layer_visible[flag]
                r.layer_visible[flag] = False
                r.shadow_dirty = True
                self.draw(f"{key} layer {flag}")
                r.layer_visible[flag] = prev
            for kind in ("snow","rain","clear"):
                r.weather = kind
                r.snow_cover = kind=="snow"
                for i in range(22):
                    self.draw(kind,full=i%10==0,dt=.1)
            r.shadows_on = False
            self.draw("no shadows")
            r.shadows_on = r.shadow_dirty = True
        print("scenes, layers and weather OK",self.frames)

    def photos(self):
        """露光中に時刻を固定し、撮影用の解像度・縦横比が次のフレームに残らないことを確認。"""
        r = self.r
        r.set_shader(4)
        r.set_quality(2)
        r.pins_visible = True
        for key in ("spring","moonrise","shallows","galactic","rainbow","perseid","autumn"):
            BY_KEY[key].apply(r)
            r.star_guide_enabled = key=="galactic"
            self.draw(key)
            current = (r.size, r.q, r.fov, r.bloom_on, r.pins_visible)
            for size,samples in (((640,360),4), ((320,576),2)):
                with photograph.Capture(r,size) as cam:
                    data = cam.take(self.tick, samples)
                    self.frames += samples
                    if len(data)!=3*size[0]*size[1] or np.std(np.frombuffer(data,dtype="u1"))<3.:
                        raise ValueError(f"{key} empty photo")
                if current!=(r.size, r.q, r.fov, r.bloom_on, r.pins_visible):
                    raise ValueError(f"{key} screen settings changed")
                self.draw(f"{key} resumed")
        r.star_guide_enabled = False
        print("photos OK",self.frames)

    def tour(self):
        """連続したカットと巻き戻しで、動く水面や雲のキャッシュも切り替わることを確認。"""
        from sapporo_tour import CUTS, STARTS, Tour
        r = self.r
        r.set_quality(2)
        r.set_shader(4)
        r.pins_visible, r.star_guide_enabled = True, True
        BY_KEY["orion"].apply(r)
        self.draw("starting view")
        original = r.sky_date,r.night_hour,r.pins_visible,r.star_guide_enabled
        tour = Tour(r)
        def visit(i, fraction):
            cut = CUTS[i]
            tour.seek(STARTS[i]+cut.length*fraction)
            self.tick = tour.frame(0.) - 1./30.
            if tour.index!=i or tour.current.key!=cut.key:
                raise ValueError(f"wrong cut {cut.key}")
            self.draw(f"tour {i}/{fraction}")
            if r.pins_visible or r.star_guide_enabled:
                raise ValueError("tour overlays")
        try:
            for i in range(len(CUTS)):
                for f in (0.,.17,.5,.83,.99999):
                    visit(i,f)
            for i in reversed(range(len(CUTS))):
                visit(i,.5)
            held = tour.viewpoint()
        finally:
            tour.close()
        self.draw("return from tour")
        if original!=(r.sky_date,r.night_hour,r.pins_visible,r.star_guide_enabled):
            raise ValueError("tour state")
        held.apply(r)
        r.star_guide_enabled = False
        self.draw("tour viewpoint")
        saved = r.tick
        with photograph.Capture(r,(640,360)) as cam:
            images = []
            for seconds in (.0,.125,.5):
                image = cam.expose(saved,seconds)
                self.frames += photograph.exposure_samples(seconds)
                images.append(np.frombuffer(image,dtype=np.uint8))
            if min(np.count_nonzero(images[0]!=im) for im in images[1:])<.005*images[0].size:
                raise ValueError("shutter not applied")
        if r.tick!=saved:
            raise ValueError("shutter changed scene time")
        self.draw("after exposure")
        print("tour and shutter OK",self.frames)

    def full_day(self):
        r = self.r
        r.set_quality(2)
        r.set_shader(3)
        scene = BY_KEY["sunset"]
        scene.apply(r)
        averages = []
        for minute in range(1440):
            r.set_sky(scene.day,minute/60.)
            self.draw(minute,full=minute%30==0)
            rgb = np.frombuffer(self.fb.read(),dtype="u1").reshape(-1,3)
            averages.append(rgb[::47].mean(0))
            if minute%240==239:
                print("hour",(minute+1)//60,"mean RGB",np.rint(averages[-1]).astype(int))
        jump = np.max(np.abs(np.diff(averages,axis=0)),axis=1)
        worst = int(np.argmax(jump))
        print("max change per minute",worst,round(jump[worst],2))
        if jump[worst]>24:
            raise ValueError("abrupt light transition")
        print("24 h OK",self.frames)


def event_controls():
    """食の低速再生と、いつもの 24 時間再生を交互に使う。"""
    from datetime import date
    from sky_panel import SkyPanel
    from tm3d_app import WEATHER_NAMES

    panel = SkyPanel(WEATHER_NAMES)
    tracked = []
    panel.trackChanged.connect(tracked.append)
    for day,seq in eclipses.SEQUENCES.items():
        panel.set_time(day,round(seq.peak))
        panel.replay.click()
        panel.timer.stop()
        if not panel.replaying or panel.timeline.value()!=0 or tracked[-1]!=seq.body:
            raise RuntimeError("食の再生を開始できません")
        end = panel.timeline.maximum()
        for i in range(1,end+1):
            panel._advance()
            if panel.timeline.value()!=i or abs(panel.hour-seq.minute(i/end)/60.)>1.e-6:
                raise RuntimeError("再生位置と日時の不一致")
        if panel.replaying or panel.play.isChecked():
            raise RuntimeError("再生終了")
        panel.replay.click()
        panel.timeline.setValue(end//2)
        if panel.timer.isActive() or abs(panel.hour-seq.peak/60.)>1.e-6:
            raise RuntimeError("食の中心への移動")
        panel.set_time(date(2024,2,29),1439)
        panel.play.click()
        panel._advance()
        panel.play.click()
        if panel.minute or panel.day!=date(2024,3,1) or not panel.event_row.isHidden():
            raise RuntimeError("通常の日時に戻れません")
    panel.close()
    print("event controls OK")


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--map",type=Path,default=ROOT/"maps"/"sapporo_station.tm3d")
    args.add_argument("--compare-map",type=Path)
    args.add_argument("--day",action="store_true")
    args.add_argument("--width",type=int,default=704)
    opts = args.parse_args()
    app = QApplication([])
    for file in ("consolab.ttf","YuGothM.ttc"):
        font = Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"/file
        if font.exists():
            QFontDatabase.addApplicationFont(str(font))
    event_controls()
    v = TestView(opts.width)
    v.load(opts.map)
    v.suite()
    v.photos()
    v.tour()
    if opts.day:
        v.full_day()
    if opts.compare_map:
        v.load(opts.compare_map)
        if v.r.map.sapporo or v.r.map.meta.get("sapporo_streets"):
            raise ValueError("札幌以外の地図で検査してください")
        v.map_view()
        for shader in range(5):
            v.r.set_shader(shader)
            for weather in ("clear","rain","snow"):
                v.r.weather = weather
                v.r.snap_weather()
                v.draw(weather)
    v.r.dispose_map()
    v.check("cleanup")
    print("OK",v.frames)
    app.quit()


if __name__ == "__main__":
    main()
