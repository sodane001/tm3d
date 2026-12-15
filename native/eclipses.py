"""地球と月の影。時刻は日本時間、観測点は札幌駅、ベクトルの単位は地球の赤道半径。

地心から見た太陽・月の位置は JPL DE440s と Skyfield から作成した標本を補間する。
空と水面は共通の円盤を用い、街の照明は見かけの面積を使って弱める。
"""
from datetime import date
from functools import lru_cache
from math import acos, asin, cos, floor, pi, radians, sin, sqrt
from pathlib import Path
from typing import NamedTuple

import numpy as np

EARTH = 6378.137
MOON = 1737.4/EARTH
SUN = 695700./EARTH
# 大気による地球の影の拡大を近似。部分食と皆既食の間では暗く赤みがかる。
# Danjon 法 https://eclipse.gsfc.nasa.gov/LEcat5/shadow.html
SHADOW = (1.+1./85.)/MOON


def observer(latitude, height):
    """地球の扁平率を反映した観測者位置。東・上・南。"""
    a = radians(latitude)
    e2 = .00669437999014
    n = 1./sqrt(1.-e2*sin(a)**2)
    return np.array((.0,n*(1.-e2*sin(a)**2)+height/(EARTH*1000.), n*e2*sin(a)*cos(a)))


OBSERVER = observer(43.068,17.89)


@lru_cache(maxsize=1)
def table():
    with np.load(Path(__file__).resolve().parent/"data"/"ephemeris.npz",allow_pickle=False) as f:
        data = np.asarray(f["v"],dtype=np.float64)
    data.flags.writeable = False
    return data


def apparent(days, rotation):
    """速度の速い地球の自転だけは描画時刻で、地心位置は 6 時間ごとの 4 点で解く。"""
    x = (days+3.)*4.
    k = floor(x)
    data = table()
    if not 1<=k<len(data)-2:
        return None
    t = x-k
    weights = np.array((-t*(t-1)*(t-2)/6., (t+1)*(t-1)*(t-2)/2.,
                        -(t+1)*t*(t-2)/2., (t+1)*t*(t-1)/6.))
    pair = (weights @ data[k-1:k+3].reshape(4,6)).reshape(2,3)
    solar,lunar = pair @ rotation.T - OBSERVER
    s = float(np.linalg.norm(solar))
    m = float(np.linalg.norm(lunar))
    return solar/s,lunar/m,s,m


def overlap(d, r):
    """単位円に半径 r の円が重なる面積の割合。部分・内接・外接に対応。"""
    if d>=1.+r:
        return .0
    if d<=abs(1.-r):
        return min(1.,r*r)
    a = max(-1.,min(1.,(d*d+1.-r*r)/(2.*d)))
    b = max(-1.,min(1.,(d*d+r*r-1.)/(2.*d*r)))
    return max(.0,min(1.,(acos(a)+r*r*acos(b)-d*sqrt(max(.0,1.-a*a)))/pi))


class Occultation(NamedTuple):
    light: float = 1.
    moon_light: float = 1.
    # 太陽を覆う月（中心ベクトルと見かけの半径）。
    disk: tuple = (.0,.0,.0,.0)
    # 月の中心から見た地球の影（中心の差と太陽半径を月半径で割った値）。
    shadow: tuple = (.0,.0,.0,.0)
    phase: str = ""


CLEAR = Occultation()


def geometry(sun, moon, sdist, mdist, show_sun):
    cosine = float(sun @ moon)
    if sun[1]>-.03 and cosine>.9998:
        rs = asin(SUN/sdist)
        rm = asin(MOON/mdist)
        angle = acos(max(-1.,min(1.,cosine)))
        obscured = overlap(angle/rs,rm/rs)
        if obscured>0.:
            # 太陽を拡大しても、月との大きさと距離の比を崩さない。
            scale = show_sun/rs
            center = sun+(moon-sun)*scale
            center /= np.linalg.norm(center)
            phase = ("金環日食" if rm<rs else "皆既日食") if angle<=abs(rs-rm) else "部分日食"
            return Occultation(1.-obscured,1.,(*center,rm*scale),phase=phase)
    if moon[1]>-.03 and cosine<-.996:
        # 月食の地球の影は地心で計算。観測地による月の視差を取り除く。
        a = sun*sdist + OBSERVER
        a /= np.linalg.norm(a)
        p = moon*mdist + OBSERVER
        offset = (a*float(a @ p)-p)/MOON
        d = float(np.linalg.norm(offset))
        penumbra = np.linalg.norm(p)/MOON*SUN/sdist
        if d < SHADOW+penumbra+1.:
            umbra = SHADOW-penumbra
            phase = "皆既月食" if d<=umbra-1. else "部分月食" if d<=umbra+1. else "半影月食"
            # 街に届く光は、半影から本影までの円の重なりを積分。
            attenuation = sum(overlap(d,umbra+penumbra*(i+.5)/12.) for i in range(24))/24.
            return Occultation(1.,1.-.974*attenuation,shadow=(*offset,penumbra),phase=phase)
    return CLEAR


class Sequence(NamedTuple):
    """食の中心付近だけゆっくり進む。時刻は午前 0 時からの分。"""
    body: str
    peak: float
    span: float
    speed: float

    def minute(self, fraction):
        x = min(1.,max(-1.,fraction*2.-1.))
        return self.peak + x*(self.speed+(self.span-self.speed)*x*x)

    def fraction(self, minute):
        lo,hi = .0,1.
        for _ in range(16):
            mid = (lo+hi)*.5
            if self.minute(mid)<minute:
                lo = mid
            else:
                hi = mid
        return (lo+hi)*.5


SEQUENCES = {
    date(2030,6,1): Sequence("sun",16*60+56+40/60.,80.,4.),
    date(2026,3,3): Sequence("moon",20*60+34.,149.,109.),
}
