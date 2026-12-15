"""札幌の空を GPU 上で生成。雲の積分を分割し、カメラ移動中にも使い回す。"""
import math
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image

import celestial
import eclipses
import horizon
import meteors
import shaders
import sky_shaders

# 幅・高さ・雲層のステップ数。前後 2 枚と、次の時刻を先読みするための 1 枚を持つ。
QUALITY = ((736, 272, 10), (1152, 440, 15), (2112, 784, 23), (2688, 1016, 28), (3456, 1264, 34))
PERIOD = .32
# 赤道座標（J2000）から銀河座標への回転。銀河の明るい部分は恒星表の星密度も参照する。
GALACTIC = np.array([[-.05487556, -.87343709, -.48383502],
                     [ .49410943, -.44482963,  .74698224],
                     [-.86766615, -.19807637,  .45598378]])


def _density(ctx):
    """背景の暗い星は NASA SVS の銀河座標。明るい星は独立に描画する。"""
    with np.load(Path(__file__).resolve().parent/"data"/"milky_way.npz") as f:
        rg = f["rg"]
    texture = ctx.texture((rg.shape[1],rg.shape[0]),2,rg)
    texture.repeat_y = False
    texture.build_mipmaps()
    texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
    return texture


def _volume(side=128):
    """周期境界で連続する大小の雲の濃淡。外部のノイズ画像や SciPy に依存しない。"""
    rng = np.random.default_rng(58310)

    def octave(freq):
        q = np.arange(side, dtype=np.float32) * (freq/side)
        i = np.floor(q).astype(np.int32)
        f = q - i.astype(np.float32)
        f = f*f*(3. - 2.*f)
        a = rng.random((freq,)*3, dtype=np.float32)
        for axis in range(3):
            weight = f.reshape(tuple(side if k == axis else 1 for k in range(3)))
            b = np.take(a, i, axis=axis)
            a = b + (np.take(a, (i+1) % freq, axis=axis) - b) * weight
        return a - .5

    field = np.empty((side, side, side, 2), np.uint8)
    for channel, frequencies in enumerate(((5, 10, 21, 39, 68), (13, 26, 53, 89))):
        f = sum(octave(freq) * (.58**j) for j, freq in enumerate(frequencies))
        field[..., channel] = np.clip(f * 137. + 127.5, 0., 255.).astype(np.uint8)
    return field


def _billows(side=64):
    """雲の盛り上がりと、縁のちぎれ方に使う周期的な Worley ノイズ 2 種。"""
    rng = np.random.default_rng(1326)
    volume = np.empty((side, side, side, 2), np.uint8)
    for channel, frequency in enumerate((5, 11)):
        sites = rng.random((3,frequency,frequency,frequency), dtype=np.float32) * .86 + .07
        f = np.arange(side, dtype=np.float32) * (frequency / side)
        base = np.floor(f).astype(np.int32)
        frac = f - base.astype(np.float32)
        minimum = np.ones((side,)*3, dtype=np.float32)
        for offset in np.ndindex(3,3,3):
            step = np.array(offset) - 1
            idx = np.ix_(*[(base + int(i)) % frequency for i in step])
            d2 = 0.
            for axis in range(3):
                q = frac.reshape(tuple(side if k == axis else 1 for k in range(3)))
                delta = sites[axis][idx] - (q - float(step[axis]))
                d2 += delta*delta
            np.minimum(minimum, d2, out=minimum)
        volume[...,channel] = ((1.-np.sqrt(minimum))*255.).astype(np.uint8)
    return volume


def _write(uniform, a):
    uniform.write(np.ascontiguousarray(a.T, dtype="f4"))


_DOME = (0., 0., 1., 1.)
_DETAIL = ((512,320), (768,480), (1152,720), (1472,920), (1920,1200))


def _detail_area(cam, previous):
    """望遠で必要な方位・仰角の範囲。真北で天空図の左右をまたぐことがある。"""
    # 透視投影の中心、四隅と上下端を球面へ戻す。画面の外に少し余白をとり、
    # わずかなカメラ移動では同じ高精細な空をそのまま利用する。
    ray = np.linalg.inv(cam["vp"][[0,1,3], :3])
    c = ray[:, 2]
    samples = np.array([c+s*ray[:,0]+t*ray[:,1] for s in (-1.,.0,1.) for t in (-1.,1.)])
    el = np.arcsin(np.clip(samples[:,1] / np.linalg.norm(samples,axis=1),-1.,1.))
    y = np.where(el<0.,.25*(1.+np.arctan(el*7.)/math.atan(3.5*math.pi)),
                 .25+.75*(np.abs(el)*2./math.pi)**(1./1.21))
    low, high = max(.0,float(y.min())), min(1.,float(y.max()))
    az = math.atan2(c[0], c[2]) / (2.*math.pi) + .5
    away = np.hypot(*c[[0,2]]) - abs(c[1])*cam["tan"][1]
    if high-low < .003 or away < .001:
        return None
    dx = math.atan2(cam["tan"][0],away)/(2.*math.pi)
    if dx > .32:
        return None
    if previous is not None:
        x, y, w, h = previous
        u = (az-x) % 1.
        if (dx+.05*w < u < .95*w-dx and y+.05*h < low and high < y+.95*h
                and w < 3.6*dx and h < 1.8*(high-low)):
            return previous
    w, h = dx*2.52, (high-low)*1.26
    return (az-.5*w, .5*(low+high-h), w, h)


class _SkyTile:
    """天空図 1 枚分の遠景。2 枚を補間しつつ、次の雲を画面裏で分けて計算する。"""
    def __init__(self, ctx, origin, shared=None):
        self.ctx = ctx
        self.hills = horizon.Hills(ctx,origin,shared)
        self.buffers, self.textures = [], []
        self.eye = self.key = self.area = self.res = None
        self.start = self.blend = self.oc = self.snow = self.cover = .0
        self.old = self.new = self.pending = self.done = 0

    def release(self):
        self.hills.release()
        for item in self.buffers + self.textures:
            item.release()

    def _resize(self, res):
        for t in self.buffers + self.textures:
            t.release()
        self.buffers.clear()
        self.textures.clear()
        self.res = res
        for _ in range(3):
            tex = self.ctx.texture(res, 4, dtype="f2")
            tex.repeat_x = self.area == _DOME
            tex.repeat_y = False
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.textures.append(tex)
            self.buffers.append(self.ctx.framebuffer([tex]))

    def _render(self, sky, target, y, rows, tick):
        if rows <= 0:
            return
        self.buffers[target].use()
        self.ctx.viewport = (0, y, self.res[0], rows)
        p = sky.cloud
        self.hills.bind(p)
        sky.volume.use(0)
        sky.density.use(1)
        sky.cells.use(5)
        p["uGroundSnow"].value = self.cover
        p["uRes"].value = self.res
        p["uArea"].value = self.area
        p["uEye"].value = tuple(self.eye)
        p["uOvercast"].value = self.oc
        # 同じ時刻のまま雨や雪に切り替わっても、更新済みの空の色を使う。
        # 分割描画の途中で変わると、帯ごとに色がずれてしまう。
        p["uZenith"].value = self.zenith
        p["uHorizon"].value = self.horizon
        p["uTime"].value = tick
        sky.cloud_vao.render(moderngl.TRIANGLES, vertices=3)

    def update(self, sky, cam, res, area, conditions, wx):
        self.area = area
        if res != self.res:
            self._resize(res)
        key = (res, area, conditions)
        h = res[1]
        tick, oc = sky.tick, wx["oc"]
        cover = wx.get("cover",.0)
        max_move = 91. if area == _DOME else max(5., min(23., area[2]*180.))
        refresh = (key != self.key or abs(oc-self.oc) >= .055 or (oc in (0.,.92,1.) and oc != self.oc)
                   or abs(wx["fall"]-self.snow) > .15 or tick < self.start or tick-self.start > 2.*PERIOD
                   or abs(cover-self.cover) > .11 or (cover in (.0,1.) and cover != self.cover)
                   or (wx["fall"] in (.0,1.) and wx["fall"] != self.snow)
                   or np.linalg.norm((cam["eye"] - self.eye)*[1.,4.,1.]) > max_move)
        if refresh:
            self.key, self.start, self.oc, self.snow = key, tick, oc, wx["fall"]
            self.zenith = tuple(sky.sun["zenith"])
            self.horizon = tuple(sky.sun["horizon"])
            self.old, self.new, self.pending, self.done = 0, 0, 1, 0
        if not self.done:
            self.eye = np.array(cam["eye"], float)
            self.cover = wx.get("cover",.0)
            # 全天では下半分だけに地形を描く。望遠の窓では全行を使う。
            relief = (0.,0.,1.,.5) if area == _DOME else area
            profile_size = self.res if area == _DOME else (self.res[0],2*h)
            self.hills.update(profile_size,self.eye,relief,sky.backdrop)
        if refresh:
            self._render(sky,self.new,0,h,tick)
            self.blend = .0
            return
        elapsed = (tick - self.start) / PERIOD
        if self.done < h:
            end = min(h, int(math.ceil(elapsed*h/8.))*8)
            self._render(sky,self.pending,self.done,end-self.done,self.start+PERIOD)
            self.done = end
        if elapsed >= 1.:
            self.old, self.new = self.new, self.pending
            self.pending, self.done = (self.new+1) % 3, 0
            self.start += PERIOD
            elapsed -= 1.
        self.blend = min(1., elapsed)

    def bind(self, p, prefix, location):
        self.textures[self.old].use(location)
        self.textures[self.new].use(location+1)
        p[prefix+"A"].value, p[prefix+"B"].value = location, location+1
        p[prefix+"Blend"].value = self.blend


class Atmosphere:
    def __init__(self, ctx, origin=None):
        self.ctx = ctx
        self.origin = origin
        self.dome = _SkyTile(ctx, origin)
        self.detail = None
        self.shower = None
        self.conditions = None
        self.cloud = ctx.program(vertex_shader=shaders.skyVS, fragment_shader=sky_shaders.CLOUD_FS)
        self.cloud_vao = ctx.vertex_array(self.cloud, [])
        self.sky = ctx.program(vertex_shader=shaders.skyVS, fragment_shader=sky_shaders.SKY_FS)
        self.sky_vao = ctx.vertex_array(self.sky, [])
        self.stars = ctx.program(vertex_shader=sky_shaders.STAR_VS, fragment_shader=sky_shaders.STAR_FS)
        self.streaks = ctx.program(vertex_shader=sky_shaders.TRAIL_VS,fragment_shader=sky_shaders.TRAIL_FS)
        catalog = celestial.read_stars()
        self.star_directions = catalog[:,:3]
        self.magnitudes = catalog[:, 3].copy()
        self.planet_count = len(celestial.PLANET_NAMES)
        self.planet_data = None
        self.star_buffer = ctx.buffer(np.vstack((np.zeros((self.planet_count,5),'f4'), catalog)))
        self.star_vao = ctx.vertex_array(self.stars, [(self.star_buffer, "3f 1f 1f", "aDir", "aMag", "aBV")])
        self.arc_vao = ctx.vertex_array(self.streaks, [(self.star_buffer,"3f 1f 1f /i","aDir","aMag","aBV")])
        self.density = _density(ctx)
        self.lunar = self._lunar_maps(False)
        self.telephoto = None
        self.zoom_moon = False
        self.pixel_angle = .001
        self.star_intensity = 1.
        vapour = _volume()
        self.volume = ctx.texture3d(vapour.shape[:3], 2, vapour)
        self.volume.build_mipmaps()
        self.volume.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        cells = _billows()
        self.cells = ctx.texture3d(cells.shape[:3], 2, cells)
        self.cells.build_mipmaps()
        self.cells.filter = self.volume.filter
        self.cloud["uVapour"].value = 0
        self.cloud["uBillows"].value = 5
        self.cloud["uDensity"].value = 1

    def _lunar_maps(self, detail):
        # NASA's Scientific Visualization Studio, CGI Moon Kit (LRO/LROC WAC)。
        # 北が画像の上。GL の v=0 に先頭行を置き、シェーダ側で緯度を反転する。
        data = Path(__file__).resolve().parent / "data"
        color, height = (("lroc_color_poles_4k.tif", "ldem_16_uint.tif") if detail else
                         ("lroc_color_poles_1k.jpg", "ldem_4_uint.tif"))
        with Image.open(data/color) as img:
            lunar = self.ctx.texture(img.size, 3, img.convert("RGB").tobytes())
        try:
            # LOLA の 16 bit 符号なし整数は半径 1727.4 km から 0.5 m 刻み。
            with Image.open(data/height) as img:
                height_km = np.array(img, dtype="f4")
                height_km *= .0005
                height_km -= 10.
                lola = self.ctx.texture(img.size, 1, height_km.astype("f2"), dtype="f2")
        except Exception:
            lunar.release()
            raise
        for image in (lunar, lola):
            image.repeat_y = False
            image.build_mipmaps()
            image.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return lunar, lola

    def _select_moon(self, detail):
        # 望遠を使った時だけ拡大用のテクスチャを展開。通常表示は常に同じ画像を使う。
        if detail and self.telephoto is None:
            try:
                self.telephoto = self._lunar_maps(True)
            except (OSError, MemoryError, moderngl.Error):
                self.telephoto = ()
        self.zoom_moon = bool(detail and self.telephoto)

    def release(self):
        if self.shower is not None:
            self.shower.release()
        if self.detail is not None:
            self.detail.release()
        self.dome.release()
        for item in [self.star_vao, self.arc_vao, self.star_buffer, self.stars, self.streaks,
                     self.density, *self.lunar, *(self.telephoto or ()),
                     self.cloud_vao, self.cloud, self.volume, self.cells, self.sky_vao, self.sky]:
            item.release()

    def update(self, cam, sun, wx, quality, shade, tick, cloudiness, star_intensity=1., lens=1, trails=0,
               backdrop=.0, effect="none"):
        """全天を保ったまま望遠時だけもう 1 枚、画角に合わせた高精細な雲と山を作る。"""
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        w, h, steps = QUALITY[quality]
        if shade >= 4:
            steps = min(40, int(steps * 1.42))
        self._select_moon(quality >= 1 and lens >= 5 and sun["moon"][1] > -.06)
        self.sun = sun
        self.tick = tick
        self.star_intensity = min(2.5,max(.0,star_intensity))
        self.trails = min(120,max(0,trails))
        galaxy_gain = self.star_intensity*(1.-.35*(self.trails/120.)**.5)
        self.backdrop = backdrop
        self.effect = effect
        optics = {"rainbow": 1,"halo": 2}.get(effect,0)
        conditions = (steps, tuple(sun["sun"]), cloudiness, galaxy_gain, backdrop, optics)
        if self.conditions != conditions:
            self.conditions = conditions
            p = self.cloud
            p["uStarGain"].value = galaxy_gain
            _write(p["uGalactic"], GALACTIC @ sun["stars"].T)
            p["uSteps"].value = steps
            p["uOptics"].value = optics
            p["uCloudiness"].value = cloudiness
            p["uMoonLight"].value = sun["moonlight"]
            p["uSunLight"].value = sun["eclipse"].light
            p["uNight"].value = sun["night"]
            for name, field in (("uSun","sun"),("uMoon","moon")):
                p[name].value = tuple(sun[field])
        self.dome.update(self,cam,(w,h),_DOME,conditions,wx)
        area = _detail_area(cam, self.detail.area if self.detail else None) if lens > 1 else None
        if area is not None:
            if self.detail is None:
                self.detail = _SkyTile(self.ctx,self.origin,self.dome.hills)
            self.detail.update(self,cam,_DETAIL[quality],area,conditions,wx)
        elif self.detail is not None:
            self.detail.release()
            self.detail = None

    def bind(self, p):
        """すべてのパスで同じ時刻と透過率を使う。"""
        self.dome.bind(p, "uSky", 10)
        if "uDetailArea" in p:
            if self.detail is not None:
                self.detail.bind(p, "uDetail", 0)
                p["uDetailArea"].value = self.detail.area
            else:
                p["uDetailArea"].value = (.0, .0, .0, .0)
        sun = self.sun
        event = sun["eclipse"]
        if "uOccult" in p:
            p["uOccult"].value = event.disk
        if "uSunLight" in p:
            p["uSunLight"].value = event.light
        if "uUmbra" in p:
            p["uUmbra"].value = event.shadow
            p["uEarthRadius"].value = eclipses.SHADOW
        if "uToSun" in p:
            p["uToSun"].value = tuple(sun["sun"])
        if "uSunSize" in p:
            p["uSunSize"].value = sun["sun_size"]
        if "uToMoon" in p:
            p["uToMoon"].value = tuple(sun["moon"])
            p["uMoonSize"].value = sun["moon_size"]
        if "uMoonLight" in p:
            p["uMoonLight"].value = sun["moonlight"]
        if "uLunar" in p:
            color, height = self.telephoto if self.zoom_moon else self.lunar
            color.use(14)
            height.use(15)
            p["uLunar"].value = 14
            p["uLola"].value = 15
            p["uPixelAngle"].value = self.pixel_angle
            _write(p["uLunarFrame"], sun["lunar"])

    def draw(self, cam, h, alpha):
        ctx = self.ctx
        rays = np.linalg.inv(cam["vp"][[0, 1, 3], :3])
        self.pixel_angle = float(2. * np.linalg.norm(rays[:, 1]) / h)
        self.bind(self.sky)
        sun = self.sun
        self.sky["uNight"].value = sun["night"]
        self.sky["uAlpha"].value = alpha
        _write(self.sky["uViewRay"], rays)
        self.sky_vao.render(moderngl.TRIANGLES, vertices=3)
        darkness = -float(sun["sun"][1])
        if darkness < .001 or self.dome.oc >= .985 or self.star_intensity <= .0:
            return
        if sun["planets"] is not None and self.planet_data is not sun["planets"]:
            self.planet_data = sun["planets"]
            self.star_buffer.write(self.planet_data)
        p = self.stars
        self.bind(p)
        p["uTime"].value = self.tick
        power = self.star_intensity**.82 * (1. - .26*sun["moonlight"])
        p["uStrength"].value = power*(.27 if self.trails else 1.)
        p["uDark"].value = darkness
        cutoff = min(8.1, 5.19 + self.star_intensity*1.42)
        p["uLimit"].value = cutoff
        p["uPlanetCount"].value = self.planet_count
        p["uScale"].value = min(3.5, max(.91, (h/790.)**.78))
        _write(p["uRotation"], sun["stars"])
        _write(p["uVP"], cam["vp"])
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        visible = self.planet_count + int(np.searchsorted(self.magnitudes,cutoff+.45))
        self.star_vao.render(moderngl.POINTS, vertices=visible)
        if self.trails:
            self._draw_arcs(cam,h,power)
        if self.effect in meteors.SHOWERS:
            if self.shower is None:
                self.shower = meteors.Shower(ctx)
            self.shower.draw(self,cam,h,power)
        ctx.disable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = moderngl.DEFAULT_BLENDING

    def _draw_arcs(self,cam,h,power):
        """恒星 1 個につき細い帯 1 本。地球の自転角は現在時刻から指定した分だけさかのぼる。"""
        p = self.streaks
        self.bind(p)
        lat = math.radians(celestial.LAT)
        arc = math.radians(360.985647366*self.trails/1440.)
        segments = min(160,max(10,math.ceil(arc/math.sqrt(.080*self.pixel_angle))))
        limit = min(6.35,4.45+.83*self.star_intensity)
        p["uSegments"].value = segments
        p["uArc"].value = arc
        p["uScale"].value = min(4.,max(1.13,(h/700.)**.78))
        p["uPole"].value = (.0,math.sin(lat),-math.cos(lat))
        p["uSize"].value = self.ctx.viewport[2:]
        p["uLimit"].value = limit
        p["uStrength"].value = power*.352
        p["uPlanetCount"].value = self.planet_count
        _write(p["uRotation"],self.sun["stars"])
        _write(p["uProject"],cam["vp"][[0,1,3],:3])
        count = self.planet_count + int(np.searchsorted(self.magnitudes,limit+.19))
        self.arc_vao.render(moderngl.TRIANGLE_STRIP,vertices=2*(segments+1),instances=count)
