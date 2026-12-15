"""「空と光」の風景ツアー。アプリと書き出し用のカメラで同じ座標と時間を使う。"""
from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import accumulate
import math

from sapporo_scenes import BY_KEY, LENSES


@dataclass(frozen=True)
class Cut:
    key: str
    length: float
    title: str
    # 視点の始点・終点。基準からの差分（角度は度、距離と高さは m）。
    yaw: tuple = (0.,0.)
    pitch: tuple = (0.,0.)
    east: tuple = (0.,0.)
    north: tuple = (0.,0.)
    lift: tuple = (0.,0.)
    zoom: tuple = (0.,0.)
    hour: tuple = ()
    speed: float = 1.
    start: float | None = None
    lens: float | None = None
    waves: float | None = None


# 80 BPM、4/4 拍子。1 小節 3 秒。カットの境目は半小節単位。
CUTS = (
    Cut("pond",6,"夜明けの菖蒲池",(-6.,3.),(-9.,3.),(.1,1.8),(-.3,.9),(.04,.73),
        hour=(5.772,6.031),speed=1.86,waves=.18),
    Cut("morning",4.5,"朝の並木",(4.,-4.),(-4.,9.),(-.55,.69),(.32,-.64),(0.,.73),speed=.86),
    Cut("spring",3,"春の水鏡",(-6.,-2.),(2.,1.),zoom=(3.,1.)),
    Cut("winter",3,"道庁の冬",(-2.,2.),(1.,0.),zoom=(1.,-1.)),
    Cut("autumn",4.5,"菖蒲池の紅葉",(7.,-5.),(1.,-2.),zoom=(2.,-3.),speed=.86),
    Cut("glass",4.5,"札幌駅の星時計",(6.,-4.),(-5.,4.),(1.05,-.94),(-.78,.54),(.0,.56),speed=1.42),
    Cut("station",4.5,"南口から駅舎へ",(-18.,7.),(7.,-5.),lift=(-10.,8.),zoom=(-3.,-12.)),
    Cut("halo",4.5,"冬の太陽",(-7.,5.),(-5.,3.),(-1.,.7),(1.,-2.),(.08,.45),speed=1.18),
    Cut("shallows",4.5,"水底の光",(-10.,1.),(-19.,6.),(-.8,.43),(.4,-1.1),(.5,-.32),speed=.76),
    Cut("river",4.5,"豊平川の流れ",(8.,-4.),(-18.,2.),(2.,-.7),(1.,-3.),(-.7,.63),waves=1.42),
    Cut("rainbow",4.5,"雨上がりの虹",(-4.,4.),(-6.,3.),(.65,.02),(.49,-.4),(.17,.7),speed=1.15),
    Cut("riverlight",6,"水の上の夕日",(5.,-6.),(-13.,2.),(2.8,-1.6),(-4.,2.5),(-.4,.51),waves=1.26),
    Cut("sunset",6,"大通の夕暮れ",(-4.,2.),(8.,-1.),lift=(-25.,7.),zoom=(5.,-2.),hour=(16.847,17.066),speed=2.17),
    Cut("ridge",4.5,"山の端に沈む光",(.4,-.19),(-.11,.42),hour=(17.066,17.302),speed=1.88),
    Cut("dusk",7.5,"街に灯がともる",(-6.,4.),(-1.,1.),lift=(5.,-9.),zoom=(10.,-14.),hour=(17.28,18.48),speed=3.75,start=4.),
    Cut("moonrise",4.5,"月の出",(-.22,.11),(-.11,-.59),hour=(18.57,18.731),speed=1.32,lens=4.29),
    Cut("rain",4.5,"交差点の雨",(-4.5,4.),(-7.,4.),(-.46,.6),(-.58,.81),(-.53,.27),speed=.78),
    Cut("fountain",4.5,"大通公園の噴水",(-5.,.0),(-6.,0.),(-1.6,0.),(-1.3,.0),(.5,0.),speed=.82),
    Cut("snow",3,"雪の大通公園",(.0,1.8),(0.,7.),(.0,1.37),(.0,1.),(0.,.34),speed=.82),
    Cut("moon",4.5,"月夜の豊平川",(5.,-2.),(-11.,2.),(2.,-2.),(-.3,1.4),(-.3,.73),waves=.77),
    Cut("lunar",3,"月の海とクレーター",hour=(18.53,18.654)),
    Cut("galactic",6,"銀河の暗黒帯",(7.,-5.),(-10.,9.),speed=.93),
    Cut("perseid",6,"夏の流星群",(-2.7,3.8),(-7.,6.),speed=.82,start=144.32),
    Cut("trail",6,"星の軌跡",(-3.,1.),(-6.,2.),speed=.74),
)
DURATION = sum(c.length for c in CUTS)


def motion(r, c, t):
    """カット中の時刻 t（秒）に対応するカメラと光を設定し、物理描画の秒数を返す。"""
    s = BY_KEY[c.key]
    u = max(0., min(1., t/c.length))
    k = .54*u + .46*u*u*(3.-2.*u)

    def interp(pair):
        return pair[0] + k*(pair[1]-pair[0])

    yaw = math.radians(s.yaw + interp(c.yaw))
    pitch = math.radians(s.pitch + interp(c.pitch))
    x, north = s.x+interp(c.east), s.y+interp(c.north)
    if s.distance:
        level = s.height+interp(c.lift) if s.height is not None else None
        r.orbit.update(yaw=yaw,pitch=pitch,target=[x,level or .0,-north],
                       dist=s.distance+interp(c.zoom),level=level)
    else:
        r.walk.update(yaw=yaw,pitch=pitch,pos=[x,0.,-north])
        # 歩行カメラを滑らせる。地盤高が数 cm 異なる場所でも視点の高さを揃える。
        offset = interp(c.lift)+r.height_at(s.x,s.y)-r.height_at(x,north)
        r.jump_v, r.jump_h, r.step_lag = .01,max(.0,offset),max(.0,-offset)
    if c.lens is not None:
        r.lens = c.lens
    if c.hour:
        r.set_sky(s.day, c.hour[0] + (c.hour[1]-c.hour[0])*u)
    if c.waves is not None:
        r.wave_scale = c.waves
    if c.key=="trail":
        r.trails = max(1., 120.*min(1.,k*1.22))
    return (c.start if c.start is not None else s.preview_time-c.speed*c.length*.5)+t*c.speed


STARTS = (0., *accumulate(c.length for c in CUTS))


class Tour:
    """好きな場面へ移動し、停止時はカメラや表示をツアー前に戻す。"""

    # UI から反映している設定のうち、ツアー中に変更するもの。
    FIELDS = ("mode","orbit","walk","jump_h","jump_v","step_lag","selected","tracking","_last_aim",
              "lens","weather","snow_cover","wx","sky_date","hour","night","night_t","night_hour",
              "_sky_hour","_sky_switch","_sky_transition","_sky_key","trails","sky_effect",
              "cloudiness","star_intensity","wave_scale","pins_visible","star_guide_enabled",
              "clock_follows_sky","natural_disks")

    def __init__(self, renderer, start=0.):
        self.r = renderer
        self.saved = {key:deepcopy(getattr(renderer,key)) for key in self.FIELDS}
        renderer.keys.clear()
        renderer.star_guide_enabled = renderer.pins_visible = False
        renderer.clock_follows_sky = True
        renderer.natural_disks = False
        self.active = -1
        self.paused = False
        self.seek(start)

    @property
    def index(self):
        return min(len(CUTS)-1, bisect_right(STARTS,self.elapsed)-1)

    @property
    def current(self):
        return CUTS[self.index]

    @property
    def finished(self):
        return self.elapsed>=DURATION

    def seek(self, value):
        self.elapsed = min(DURATION,max(.0,value))
        self.last = None

    def advance(self, step):
        target = min(len(CUTS)-1,max(0,self.index+step))
        self.seek(STARTS[target])

    def pause(self, state):
        self.paused = state
        self.last = None

    def frame(self, now):
        if not self.paused and self.last is not None:
            # 最小化からの復帰や、初めてのシェーダーの準備で場面を飛び越さない。
            self.elapsed = min(DURATION, self.elapsed + max(0.,min(.12,now-self.last)))
        self.last = now
        i = self.index
        if self.active != i:
            BY_KEY[CUTS[i].key].apply(self.r)
            self.active = i
        return motion(self.r, CUTS[i], self.elapsed-STARTS[i])

    def viewpoint(self):
        """再生バーで選んだ瞬間を通常操作に引き継ぐ。分・望遠・軌跡だけ UI の刻みに合わせる。"""
        self.pause(True)
        tick = self.frame(.0)
        r = self.r
        scene = BY_KEY[self.current.key]
        orbit = r.mode=="orbit"
        camera = r.orbit if orbit else r.walk
        x,_,z = camera["target" if orbit else "pos"]
        return replace(scene,x=x,y=-z,preview_time=tick,
                       yaw=math.degrees(camera["yaw"]),pitch=math.degrees(camera["pitch"]),
                       height=camera.get("level"),distance=camera.get("dist",.0),
                       minute=round((r.night_hour if r.night else r.hour)*60.)%1440,
                       lens=min(LENSES,key=lambda x:abs(x-r.lens)),waves=round(100*r.wave_scale),
                       trails=min((0,15,60,120),key=lambda x:abs(x-r.trails)))

    def close(self):
        for key,value in self.saved.items():
            setattr(self.r,key,value)
        self.saved.clear()
        self.r.shadow_dirty = True
        self.r.keys.clear()
