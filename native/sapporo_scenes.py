"""札幌で光・水面・空を見やすい視点と、対応する日本時間。撮影にも同じ一覧を使う。"""
from dataclasses import dataclass
from datetime import date
import math

import celestial

LENSES = (1, 2, 5, 12)
EFFECTS = {
    "none": "なし",
    "rainbow": "雨上がりの虹",
    "halo": "日暈・月暈と幻日",
    "perseid": "ペルセウス座流星群",
    "geminid": "ふたご座流星群",
}


@dataclass(frozen=True)
class Scene:
    key: str
    title: str
    location: str
    x: float
    y: float
    yaw: float
    pitch: float
    minute: int
    height: float | None = None
    distance: float = 0.
    day: date = celestial.DEFAULT_DATE
    clouds: int = 38
    stars: int = 100
    weather: str = "clear"
    snow: bool = False
    lens: int = 1
    waves: int = 100
    trails: int = 0
    effect: str = "none"
    preview_time: float = 13.5
    follow: str = ""

    def position(self, r):
        """座標はファイルと同じ東・北。歩行視点は標高に追従し、俯瞰は注視点の高さも指定できる。"""
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        r.tracking = None
        r.lens = self.lens
        r.jump_h = r.jump_v = r.step_lag = 0.
        if self.distance:
            r.mode = "orbit"
            r.orbit = dict(target=[self.x, self.height or .0, -self.y], yaw=yaw,
                           pitch=pitch, dist=float(self.distance), level=self.height)
        else:
            r.mode = "walk"
            r.walk = dict(pos=[self.x, r.height_at(self.x,self.y)+1.6, -self.y], yaw=yaw, pitch=pitch)
        r.selected = 0
        r.shadow_dirty = True

    def apply(self, r):
        self.position(r)
        r.cloudiness = self.clouds/100.
        r.star_intensity = self.stars/100.
        r.wave_scale = self.waves/100.
        r.trails = self.trails
        r.sky_effect = self.effect
        r.weather, r.snow_cover = self.weather, self.snow
        r.snap_weather()
        r.set_sky(self.day, self.minute/60.)
        if self.follow:
            r.track(self.follow)


# 街路データの入った札幌地図だけに表示する。座標は各地物と同じ東・北（m）。
_SUMMER = date(2026, 6, 25)
STREET_SCENES = (
    Scene("tram", "狸小路の市電", "狸小路停留場と駅前通の軌道", 173.072,-1180.305,-18.4,10,13*60,5,27,day=_SUMMER),
    Scene("arcade", "狸小路の夜", "狸小路4丁目のアーケードの中", 146.159,-1199.584,102.6,12,20*60,day=_SUMMER),
    Scene("crossing", "北2条の交差点", "駅前通の横断歩道と中央分離帯", 49.451,-536.051,15.6,65,11*60,3,101,day=_SUMMER),
    Scene("chikaho", "チ・カ・ホ", "札幌駅前通地下歩行空間の7番出入口", 66.907,-543.975,161.6,7,12*60,day=_SUMMER),
    Scene("fourpla", "4PLA の角", "南1条通から札幌4丁目プレイスを見上げる", 147.659,-983.623,140.6,22,10*60,day=_SUMMER),
    Scene("moyuk", "モユクの屋上", "モユクサッポロの塔と低層部の屋上庭園", 220.075,-1154.213,-126.4,20,12*60,57,213,day=_SUMMER),
    Scene("tanuki", "狸小路の入口", "駅前通から狸小路4丁目へ", 160.178,-1196.757,100.6,24,11*60,day=_SUMMER),
    Scene("susukino", "すすきの交差点", "駅前通からココノススキノの夜景", 213.559,-1348.681,179.6,11,20*60,day=_SUMMER),
    Scene("busstop", "駅前のバス停", "札幌駅前の乗り場と歩道", -37.478,-267.105,99.6,2,12*60,day=_SUMMER),
    Scene("hydrant", "黄色い消火栓", "駅前通の歩道と赤いポスト", 51.688,-605.627,51.6,-5,10*60,day=_SUMMER),
)
STREET_KEYS = tuple(s.key for s in STREET_SCENES)


SCENES = (
    Scene("sunset", "大通の夕暮れ", "大通公園上空から西の山並み", 350,-821,98,-3,17*60+5,124,60, clouds=23),
    Scene("galaxy", "夏の天の川", "さっぽろテレビ塔を見上げて", 376,-788,-88,45,22*60,
          day=date(2026,8,12), clouds=5, stars=223),
    Scene("goldpath", "川を渡る夕日", "豊平川のさざ波と紅葉を照らす秋の夕日", 881,-1948,101.338,2,15*60+50,
          day=date(2026,10,26),clouds=19,waves=42,lens=2),
    Scene("starpond", "池に映る天の川", "中島公園の菖蒲池。波を少しずつ上げて水鏡の変化を楽しめます", 355,-2387,171,0,21*60+40,
          day=date(2026,8,12),clouds=1,waves=0,stars=250),
    Scene("station", "ガラスの反射", "札幌駅南口", -26,-30,25,1,12*60,21,71),
    Scene("morning", "朝の木漏れ日", "中島公園・菖蒲池のほとり", 289,-2421,-97.77,18.59,7*60+6, clouds=21),
    Scene("river", "豊平川の流れ", "豊平川と橋の夕景", 823,-2107,154,7,16*60+30),
    Scene("moon", "月と水鏡", "豊平川に映る月と橋の照明", 823,-2107,154,12,22*60),
    Scene("fountain", "夜の噴水", "大通公園のライトアップ", 151,-820,-87,15,22*60),
    Scene("rain", "雨の交差点", "街灯とヘッドライトが映る横断歩道", 47,-540,170,-4,22*60,weather="rain"),
    Scene("winter", "冬の池", "雪景色の北海道庁旧本庁舎", -152,-504,43,6,11*60,
          distance=32,day=date(2026,12,13),snow=True),
    Scene("firstlight", "夏至のころの朝日", "朝の光が菖蒲池と岸の木々に差し込みます", 282,-2440,-70.024,1,4*60+56,
          day=date(2026,6,24),clouds=17,waves=13),
    Scene("twomoons", "ふたつの月", "菖蒲池の月と街灯。望遠で水面に映る光を見下ろします", 306,-2440,-162.855,0,21*60+38,
          day=date(2026,5,31),clouds=15,waves=9,lens=2,stars=250),
    Scene("clock", "時計台", "木造の外壁と赤い屋根", 218,-606.5,-57,4,15*60,10.7,31),
    Scene("riverlight", "川面の夕映え", "豊平川の河岸から西へ", 766,-2481,95,6,16*60+51),
    Scene("brick", "赤れんがの夜", "北海道庁旧本庁舎のライトアップ", -217,-445,87,1,22*60,13,68),
    Scene("ridge", "山に沈む太陽", "大通公園上空から西を望遠で", 350,-821,91.907,-1.967,17*60+6,
          124,30,clouds=29,lens=5),
    Scene("moonrise", "テレビ塔と月", "ビルの谷間の月の出", 311,-819,-68.562,-1.841,18*60+39,
          76,35,day=date(2026,9,29),clouds=23,lens=5),
    Scene("orion", "冬の大三角", "豊平川から南の空へ。「星の名前と星座線」で星を確認", 813,-2109,179,33,16,
          day=date(2026,12,13),clouds=8,stars=175),
    Scene("lunar", "月面を望遠で", "大通公園の上空から月の明暗の境を観察", 350,-821,158.681,-14.878,18*60+36,
          110,35,day=date(2026,9,18),clouds=13,lens=12),
    Scene("pond", "池の朝焼け", "菖蒲池に映る朝の雲", 282.3,-2393.8,-80,4,5*60+58,waves=13),
    Scene("snow", "大通の雪明かり", "雪の舞う大通公園の夜", 151,-820,-87,15,21*60+49,
          day=date(2026,12,13),snow=True,weather="snow"),
    Scene("trail", "北天の星の軌跡", "赤れんが庁舎の上空に描く恒星の2時間の軌跡", -179,-541,9,26,22*60,
          day=date(2026,8,12),clouds=4,stars=225,trails=120),
    Scene("galactic", "豊平川の星空", "橋の向こうに広がる天の川の暗黒帯", 813,-2109,164,34,21*60+39,
          day=date(2026,8,12),clouds=4,stars=225),
    Scene("rainbow", "雨上がりの虹", "中島公園・菖蒲池に映る二重の虹", 282.3,-2393.8,-77,8,16*60+3,
          clouds=45,waves=38,effect="rainbow"),
    Scene("halo", "冬の太陽と幻日", "豊平川から見上げる氷の結晶がつくる光の輪", 823,-2107,149,23,13*60+53,
          day=date(2026,12,13),clouds=18,snow=True,effect="halo"),
    Scene("perseid", "夏の流星群", "テレビ塔と天の川を横切るペルセウス座流星群", 376,-788,-88,44,22*60,
          day=date(2026,8,12),clouds=4,stars=201,effect="perseid",preview_time=146.90),
    Scene("geminid", "冬の流星群", "豊平川から冬の大三角とふたご座流星群を見上げて", 813,-2109,175,43,22*60+36,
          day=date(2026,12,13),clouds=6,stars=207,snow=True,effect="geminid",preview_time=26.69),
    Scene("glass", "二つの星時計", "札幌駅の時計とアピアドームへの映り込み", -38,-71,-19,22,11*60),
    Scene("dome", "夜のアピアドーム", "札幌駅南口のガラス越しの照明", -14,-79,42,12,21*60),
    Scene("spring", "春の花と水鏡", "北海道庁旧本庁舎と水面に映る花", -152,-504,43,6,8*60,
          distance=32,day=date(2026,5,3),clouds=18,waves=36),
    Scene("autumn", "赤と金の水辺", "中島公園・菖蒲池に映る紅葉", 282,-2440,-75,9,15*60+6,
          7,37,day=date(2026,10,29),clouds=18,waves=36),
    Scene("shallows", "水底の光", "豊平川の橋の下で浅瀬に揺れる光", 832,-2128,154,-14,10*60+24,
          clouds=21,waves=143),
    Scene("dusk", "街に灯がともる", "大通公園の南西から夕闇のテレビ塔を望む", 92,-995,-52,9,17*60+55,
          128,117,clouds=21),
    Scene("annular", "札幌の金環日食", "2030 年 6 月の太陽を追尾。16 時 55 分ごろから光が輪を描きます", 350,-821,
          79.056,-21.154,16*60+57,124,35,day=date(2030,6,1),clouds=2,lens=12,follow="sun"),
    Scene("bloodmoon", "皆既月食", "2026 年 3 月の月を追尾。地球の影の中で赤銅色に染まります", 350,-821,
          -116.815,-33.424,20*60+34,124,35,day=date(2026,3,3),clouds=2,lens=12,stars=182,follow="moon"),
) + STREET_SCENES
BY_KEY = {s.key:s for s in SCENES}

# 同じ景色が複数の分類に入る。全件では上の順を保つ。
COLLECTIONS = {
    "sun": ("sunset","goldpath","firstlight","ridge","morning","halo","annular","pond","rainbow","riverlight","glass","autumn","station","shallows","dusk"),
    "water": ("river","starpond","goldpath","twomoons","firstlight","moon","rainbow","riverlight","pond","winter","fountain","shallows","spring","autumn"),
    "city": STREET_KEYS + ("station","rain","glass","dome","brick","clock","snow","moonrise","dusk","fountain"),
    "stars": ("galaxy","starpond","twomoons","orion","trail","galactic","perseid","geminid","lunar","moonrise","bloodmoon","annular"),
}


def gallery_keys(category, streets=False):
    names = COLLECTIONS.get(category, BY_KEY)
    return tuple(name for name in names if streets or name not in STREET_KEYS)


def parse_minutes(value):
    """コマンドラインでは 17:05 または小数の時間を受け付ける。"""
    if ":" in value:
        hour, minute = map(int,value.split(":"))
        if not 0 <= minute < 60:
            raise ValueError("分は 0〜59 を指定してください")
        result = hour*60 + minute
    else:
        result = round(float(value)*60)
    if not 0 <= result <= 1440:
        raise ValueError("時刻は 0〜24 時を指定してください")
    return result % 1440
