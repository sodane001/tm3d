"""札幌の空。日本標準時から天体の方角と、街に届く光を求める。

地図原点に立つ観測者を想定した描画用近似。測量・観測の予報には使わない。
表示期間は JPL DE440s の地心位置を使用。範囲外の太陽と恒星時の近似式は USNO、月は P. Schlyter。
惑星は NASA/JPL の近似軌道要素（1800～2050 年）と P. Schlyter の等級近似を使用。
月の自転軸と本初子午線は IAU 2009 の回転要素（JPL NAIF, PCK 00011）。
https://aa.usno.navy.mil/faq/sun_approx
https://aa.usno.navy.mil/faq/GAST
https://stjarnhimlen.se/comp/ppcomp.html
https://ssd.jpl.nasa.gov/planets/approx_pos.html
https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc
"""
from datetime import date
from functools import lru_cache
from math import asin, atan2, cos, degrees, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np

import eclipses

DEFAULT_DATE = date(2026, 9, 24)
LAT, LON = 43.068, 141.3508
SAPPORO = (LAT, LON, 17.89)      # 札幌の地図の観測地点（景色・日食の時刻はこの地点で合わせてある）
J2000 = date(2000, 1, 1)

# 水・金・地月系・火・木・土。長半径、離心率、軌道傾斜角、平均黄経、近日点黄経、昇交点黄経。
_ELEMENTS = np.array([
    [.3870993, .2056359, 7.00498, 252.25032, 77.45780, 48.33077],
    [.7233357, .0067767, 3.39468, 181.97910, 131.60247, 76.67984],
    [1.0000026, .0167112, -.00002, 100.46457, 102.93768, 0.],
    [1.5237103, .0933941, 1.84969, -4.55343, -23.94363, 49.55954],
    [5.2028870, .0483862, 1.30440, 34.39644, 14.72848, 100.47391],
    [9.5366759, .0538618, 2.48599, 49.95424, 92.59888, 113.66242],
])
_CENTURY = np.array([
    [.0000004, .0000191, -.00595, 149472.674112, .16048, -.12534],
    [.0000039, -.0000411, -.00079, 58517.815387, .00268, -.27769],
    [.0000056, -.0000439, -.01295, 35999.372450, .32327, 0.],
    [.0000185, .0000788, -.00813, 19140.302685, .44441, -.29257],
    [-.0001161, -.0001325, -.00184, 3034.746128, .21253, .20469],
    [-.0012506, -.0005099, .00194, 1222.493622, -.41897, -.28868],
])
PLANET_NAMES = ("水星", "金星", "火星", "木星", "土星")


def set_location(lat, lon, height=None):
    """観測者の位置（地図の原点）を変える。札幌以外の地図でも、その場所の空を描くため。
    時刻は日本時間のまま扱う（地図は国内を想定）。"""
    global LAT, LON
    lat, lon = float(lat), float(lon)
    if not (-90. <= lat <= 90.) or not (-180. <= lon <= 180.) or (lat == 0. and lon == 0.):
        return
    if abs(lat - LAT) < 1e-6 and abs(lon - LON) < 1e-6:
        return
    LAT, LON = lat, lon
    eclipses.OBSERVER = eclipses.observer(lat, 17.89 if height is None else float(height))
    for cached in (planets, lunar_frame, _state, eclipse):
        cached.cache_clear()


def _horizontal(days):
    """赤道座標 → 地図のワールド座標（東、上、南）。"""
    sidereal = radians((280.460625 + 360.985647366 * days + LON) % 360.)
    c, s = cos(sidereal), sin(sidereal)
    a, b = cos(radians(LAT)), sin(radians(LAT))
    return np.array([[-s, c, 0.], [a*c, a*s, b], [b*c, b*s, -a]])


def _ecliptic(lon, lat, tilt):
    x, y, z = cos(lon) * cos(lat), sin(lon) * cos(lat), sin(lat)
    return np.array([x, y*cos(tilt) - z*sin(tilt), y*sin(tilt) + z*cos(tilt)])


@lru_cache(maxsize=96)
def planets(day, hour):
    """恒星表と同じ J2000 の向きで 5 惑星を返す。見かけの等級と描画用の色指数を付ける。"""
    days = (day - J2000).days + (hour - 21.) / 24.
    orbits = _ELEMENTS + _CENTURY * (days / 36525.)
    a, e = orbits[:, :2].T
    inc, lon, peri, node = np.radians(orbits[:, 2:].T)
    M = (lon - peri + pi) % (2.*pi) - pi
    E = M + e*np.sin(M)
    for _ in range(4):
        E -= (E - e*np.sin(E) - M) / (1. - e*np.cos(E))
    # まず軌道面内で近日点を x 軸に置き、昇交点の方向・傾斜に合わせて回す。
    x, y = a*(np.cos(E)-e), a*np.sqrt(1.-e*e)*np.sin(E)
    c, s = np.cos(peri-node), np.sin(peri-node)
    u, v = c*x-s*y, s*x+c*y
    c, s = np.cos(node), np.sin(node)
    w = v*np.cos(inc)
    relative = np.column_stack((c*u-s*w, s*u+c*w, v*np.sin(inc)))
    helio = relative[[0,1,3,4,5]]
    geo = helio - relative[2]
    length = np.linalg.norm(geo, axis=1)
    rr = np.linalg.norm(helio, axis=1) * length
    phase = np.degrees(np.arccos(np.clip(np.sum(geo*helio, axis=1)/rr, -1., 1.)))
    mag = np.array([-.36, -4.34, -1.51, -9.25, -9.]) + 5.*np.log10(rr)
    mag += phase * np.array([.027, .013, .016, .014, .044])
    mag[0] += 2.2e-13 * phase[0]**6
    mag[1] += 4.2e-7 * phase[1]**3
    # 土星の環の開き具合による増光。極の向きは J2000 に固定して近似する。
    opening = abs(float(geo[4] @ np.array([.0855,.4624,.8827]))) / length[4]
    mag[4] += -2.6*opening + 1.2*opening**2
    tilt = radians(23.43928)
    x, y, z = (geo / length[:, None]).T
    bv = [.79, .69, 1.37, .82, 1.01]
    return np.column_stack((x, y*cos(tilt)-z*sin(tilt), y*sin(tilt)+z*cos(tilt), mag, bv)).astype('f4')


def _moon(days, solar_anomaly, solar_mean, tilt):
    # 月は太陽に比べて近い。地心から地表へ視点を移せるよう地球半径単位で返す。
    d = days + 1.5
    node = radians(125.1228 - .0529538083*d)
    incl = radians(5.1454)
    peri = radians(318.0634 + .1643573223*d)
    mean = radians(115.3654 + 13.0649929509*d)
    ecc = .0549
    E = mean
    for _ in range(3):
        E -= (E - ecc*sin(E) - mean)/(1. - ecc*cos(E))
    arg = peri + atan2(sqrt(1.-ecc*ecc) * sin(E), cos(E) - ecc)
    lon = node + atan2(sin(arg) * cos(incl), cos(arg))
    lat = asin(sin(incl)*sin(arg))
    F = mean + peri
    elong2 = 2. * (F + node - solar_mean)
    lon += radians(-1.274*sin(mean-elong2) + .658*sin(elong2) - .186*sin(solar_anomaly)
                   - .059*sin(2*mean-elong2) - .057*sin(mean-elong2+solar_anomaly)
                   + .053*sin(mean+elong2) + .046*sin(elong2-solar_anomaly))
    lat -= radians(.173*sin(F-elong2) + .055*sin(mean-F-elong2) + .046*sin(mean+F-elong2))
    dist = 60.2666 * (1. - ecc*cos(E)) - .58*cos(mean-elong2) - .46*cos(elong2)
    return dist * _ecliptic(lon, lat, tilt)


@lru_cache(maxsize=96)
def lunar_frame(day, hour):
    """ワールド座標から月固定座標（経度 0°、東経 90°、北極）への回転。

    月の自転と地上の視線を別々に計算することで、地表から見える領域の揺れ
    （秤動）と、空を横切るときの傾きを、夜空と水鏡の両方に反映する。
    """
    d = (day - J2000).days + (hour - 21.) / 24.
    t = d / 36525.
    # 極と自転角の主な周期項。地球時と UTC の差はこの表示倍率では無視する。
    a = radians(125.045 - .0529921*d)
    b = radians(250.089 - .1059842*d)
    c = radians(260.008 + 13.0120009*d)
    e = radians(176.625 + 13.3407154*d)
    f = radians(357.529 + .9856003*d)
    ra = radians(269.9949 + .0031*t - 3.8787*sin(a) - .1204*sin(b) + .0700*sin(c) - .0172*sin(e))
    dec = radians(66.5392 + .0130*t + 1.5419*cos(a) + .0239*cos(b) - .0278*cos(c) + .0068*cos(e))
    w = radians(38.3213 + 13.17635815*d + 3.5610*sin(a) + .1208*sin(b)
                - .0642*sin(c) + .0158*sin(e) + .0252*sin(f))
    north = np.array([cos(ra)*cos(dec), sin(ra)*cos(dec), sin(dec)])
    x = np.array([-sin(ra), cos(ra), 0.])
    y = np.array([-cos(ra)*sin(dec), -sin(ra)*sin(dec), cos(dec)])
    basis = np.array([cos(w)*x + sin(w)*y, cos(w)*y - sin(w)*x, north])
    return basis @ positions(day, hour)[3].T


@lru_cache(maxsize=96)
def _state(day, hour):
    """日付と日本時間（小数の時）。24 時を越える値はそのまま翌日に続く。"""
    days = (day - J2000).days + (hour - 9. - 12.) / 24.
    horizontal = _horizontal(days)
    result = eclipses.apparent(days,horizontal)
    if result is not None:
        sun,moon,sdist,distance = result
    else:
        mean = radians(357.529 + .98560028*days)
        lon = radians(280.459 + .98564736*days)
        solar = lon + radians(1.915*sin(mean) + .020*sin(2.*mean))
        tilt = radians(23.439 - .00000036*days)
        sun = horizontal @ _ecliptic(solar, .0, tilt)
        sdist = (1.00014-.01671*cos(mean)-.00014*cos(2.*mean))*149597870.7/eclipses.EARTH
        moon = horizontal @ _moon(days, mean, lon, tilt) - eclipses.OBSERVER
        distance = np.linalg.norm(moon)
        moon /= distance
    # J2000 の恒星位置を表示年に合わせて歳差の一次項で補正する。
    z = radians(.64062 * days / 36525.)
    t = radians(.55675 * days / 36525.)
    rz = np.array([[cos(z), -sin(z), 0.], [sin(z), cos(z), 0.], [0., 0., 1.]])
    ry = np.array([[cos(t), 0., -sin(t)], [0., 1., 0.], [sin(t), 0., cos(t)]])
    return sun, moon, distance, horizontal @ rz @ ry @ rz, sdist


def positions(day,hour):
    return _state(day,hour)[:4]


@lru_cache(maxsize=96)
def eclipse(day,hour,natural=False):
    sun,moon,distance,_,sdist = _state(day,hour)
    sr,_ = disk_radii(day,hour,distance,natural)
    return eclipses.geometry(sun,moon,sdist,distance,sr)


def _smooth(a, b, v):
    f = max(0., min(1., (v - a) / (b - a)))
    return f * f * (3. - 2. * f)


def is_night(day, hour):
    """夜モードの表示と街灯の点灯率の中間を合わせる。"""
    return bool(positions(day, hour)[0][1] < sin(radians(-2.25)))


def disk_radii(day, hour, distance, natural):
    """視半径（ラジアン）。月の距離は観測者からの地球半径単位。"""
    if not natural:
        return .00945, .0145 * 60.27 / distance
    return asin(eclipses.SUN/_state(day,hour)[4]), asin(eclipses.MOON/distance)


# 太陽高度（度）に対する、天頂・地平・拡散光・直射光の表示色。雲と天体は別に描く。
_LIGHT = np.array([
    [-12, .018,.041,.108,  .159,.159,.234,  .093,.127,.215,  .0,.0,.0],
    [ -7, .029,.080,.208,  .295,.310,.466,  .173,.217,.360,  .0,.0,.0],
    [ -3, .051,.137,.343,  .588,.511,.552,  .255,.303,.468,  .0,.0,.0],
    [  0, .082,.204,.447,  .806,.590,.479,  .357,.369,.482,  .60,.20,.074],
    [  4, .105,.252,.516,  .924,.714,.566,  .438,.456,.550,  1.09,.627,.318],
    [ 11, .118,.305,.609,  .875,.768,.715,  .465,.497,.593,  1.13,.856,.594],
    [ 24, .125,.339,.667,  .786,.828,.892,  .456,.503,.596,  1.10,.982,.828],
    [ 50, .107,.359,.727,  .758,.849,.957,  .452,.503,.605,  1.066,1.003,.925],
    [ 90, .103,.375,.759,  .732,.854,.978,  .442,.502,.587,  1.052,1.018,.974],
])


def lighting(day, hour, natural=False):
    sun, moon, distance, stars = positions(day, hour)
    sun_size, moon_size = disk_radii(day,hour,distance,natural)
    event = eclipse(day,hour,natural)
    h = degrees(asin(float(sun[1])))
    i = max(1, np.searchsorted(_LIGHT[:, 0], h))
    row0, row1 = _LIGHT[i-1], _LIGHT[i]
    t = min(1., max(0., (h-row0[0]) / (row1[0]-row0[0])))
    zen, horizon, ambient, col = (row0[1:] + t*(row1[1:]-row0[1:])).reshape(4, 3)
    # 日没頃から窓と街灯を徐々に点灯。空は太陽が沈んでからもしばらく明るい。
    night = 1. - _smooth(-7.5, 3., h)
    phase = .5 - .5*float(sun @ moon)
    moonlight = event.moon_light * phase**1.6 * _smooth(-.03, .4, float(moon[1])) * (1.-_smooth(-8., -1., h))
    zen = zen + moonlight * np.array([.015, .036, .066])
    ambient = ambient + moonlight * np.array([.021, .032, .048])
    if h >= -2.9:
        key = sun
        if event.light < 1.:
            col = col*event.light
            ambient = ambient*(.15+.85*sqrt(event.light))
    else:
        key = moon
        col = np.array([.35, .46, .66]) * moonlight
    # 光源が地平の下にある間は、影用の行列を地平すれすれで止める。
    if key[1] < .012:
        key = np.array([key[0], .012, key[2]])
        key /= np.linalg.norm(key)
    return dict(dir=key, col=col, amb=ambient, zenith=zen, horizon=horizon,
                sun=sun, moon=moon, sun_size=sun_size, moon_size=moon_size, lunar=lunar_frame(day, hour), night=night,
                eclipse=event, moonlight=moonlight, stars=stars, planets=planets(day,hour) if h < .0 else None)


@lru_cache(maxsize=1)
def read_stars():
    """HYG v4.1 の赤経・赤緯を単位ベクトルに変換。配布用の出典はファイル先頭に記載。"""
    table = Path(__file__).resolve().parent / "data" / "stars.tsv"
    ra, dec, mag, bv = np.loadtxt(table, dtype=np.float32, unpack=True)
    ra *= pi / 12.
    dec *= pi / 180.
    c = np.cos(dec)
    catalog = np.column_stack((c * np.cos(ra), c * np.sin(ra), np.sin(dec), mag, bv))
    catalog.flags.writeable = False
    return catalog
