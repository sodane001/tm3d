"""TM3D ネイティブビューアの描画エンジン（OpenGL 3.3 / moderngl）。

ブラウザを使わず、.tm3d を直接読み込んで GPU で描画する。
座標: ファイルは ENU（x 東, y 北, z 上）、描画は GL（x, y 上, -z 北）。
"""
from __future__ import annotations

import io
import math
import os
import struct
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None   # 広い範囲の航空写真は 1 億画素を超える

import moderngl

import aerial_light
import atmosphere
import bc1
import bridges
import celestial
import collide
import foliage
import fountains
import meadow
import reflection_grid
import seasons
import sapporo_shaders
import precipitation
import night_lights
import shaders
import shadow_detail
import sky_shaders
import star_guide
import vehicles
import water
import wavefield

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from tm3d import TM3DFile  # noqa: E402

PIN_COLORS = {
    "red": (230, 60, 50), "orange": (245, 145, 40), "yellow": (240, 205, 40), "green": (60, 175, 90),
    "blue": (50, 120, 230), "purple": (150, 80, 210), "white": (240, 240, 240),
}
LAYER_LABELS = {1: "建物", 2: "道路（ベクタ）", 3: "横断歩道", 4: "水域", 5: "街路樹", 6: "高架橋・高架線",
                7: "地形＋航空写真", 8: "路面標示（写真から読取）", 9: "車両（写真から立体化）",
                10: "看板（店名から生成）", 11: "街灯・夜の明かり",
                12: "街路（車道・歩道・公園）"}
OVERLAY = (2, 3, 8, 12)   # 地表に重ねて描くレイヤー
RAY_CHUNK = 2048          # レイキャスト用の三角形まとまり
DRAW_CELL = 160.0         # 描画距離で切り分ける区画の大きさ（m）
DRAW_SLACK = 24.0         # 区画の選び直しを省くための余裕（m）… これだけ動くまでは前の結果を使う
DRAW_STEPS = (200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 0)    # 選べる描画距離（m）。0 = 無制限
DRAW_DEFAULT = 0

# uFeatTex.a は 0 = 情報なし、1 = 通常。札幌の個別モデルは仕上げの種類を兼ねる。
SAPPORO_FINISH = {
    "札幌ステラプレイス センター": 2, "札幌ステラプレイス イースト": 2,
    "札幌駅": 2, "JRタワー": 2, "大丸札幌店": 2, "札幌エスタ": 2,
    "札幌市時計台": 3, "北海道庁旧本庁舎": 4, "さっぽろテレビ塔": 5, "アピアドーム": 6,
}

PROP_FINISH = {"噴水の水盤": 1, "ベンチ": 2, bridges.NAME: 3}


def sky_option(meta, key):
    """META の "sky"（省略可）: true/false、または {"enabled": …, "reflection": …}。省略した項目は true"""
    sky = meta.get("sky", True)
    if isinstance(sky, dict):
        return bool(sky.get(key, True))
    return bool(sky)


def sky_enabled(meta, origin):
    """地図の原点（緯度・経度）が分かれば、その場所の太陽・月・星で「空と光」を描く"""
    if not origin or len(origin) < 2:
        return False
    lat, lon = float(origin[0]), float(origin[1])
    if (lat == 0. and lon == 0.) or not (-90. <= lat <= 90. and -180. <= lon <= 180.):
        return False
    return sky_option(meta, "enabled")


def bench_uv(positions):
    """streets.bench の 4 個の箱ごとに木目の向きを合わせる。脚は木以外の印を付ける。"""
    if len(positions) % 80 or len(positions) == 0:
        return None
    blocks = positions.reshape(-1,80,3)
    seat = blocks[:,40:60]
    back = blocks[:,60:80]
    axis = seat[:,1,[0,2]] - seat[:,0,[0,2]]
    width = np.linalg.norm(axis, axis=1)
    if (abs(width-1.70) > .01).any():
        return None
    axis /= width[:,None]
    depth = np.stack((axis[:,1],-axis[:,0]),axis=1)
    origin = seat[:,0,[0,2]]
    uv = np.full((len(blocks),80,2),-1.,"f4")
    uv[:,40:,0] = np.einsum("ijk,ik->ij",blocks[:,40:,:][:,:,[0,2]]-origin[:,None,:],axis)
    uv[:,40:60,1] = np.einsum("ijk,ik->ij",seat[:,:,[0,2]]-origin[:,None,:],depth)/.1125
    # 背板の上端も地形に沿って傾く。板の両端にある上の点に合わせる。
    ztop = np.where(uv[:,60:,0] < .85, back[:,0:1,1],back[:,1:2,1])
    uv[:,60:,1] = 5.+(ztop-back[:,:,1])/.12
    return uv.reshape(-1,2)


# ======================================================================= 行列（行優先 numpy、GPU へは転置して送る）
def norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def perspective(fovy, aspect, n, f):
    t = 1 / math.tan(fovy / 2)
    m = np.zeros((4, 4))
    m[0, 0] = t / aspect
    m[1, 1] = t
    m[2, 2] = (f + n) / (n - f)
    m[2, 3] = 2 * f * n / (n - f)
    m[3, 2] = -1
    return m


def ortho(l, r, b, t, n, f):
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = 2 / (r - l), 2 / (t - b), -2 / (f - n)
    m[0, 3], m[1, 3], m[2, 3] = -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n)
    return m


def look_at(e, c, up):
    e, c = np.asarray(e, float), np.asarray(c, float)
    z = norm(e - c)
    x = norm(np.cross(up, z))
    y = np.cross(z, x)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = x, y, z
    m[0, 3], m[1, 3], m[2, 3] = -x @ e, -y @ e, -z @ e
    return m


def glmat(m):
    return np.ascontiguousarray(m.T, "f4").tobytes()


def to_gl(a):
    """ENU (N,3) → GL (N,3)"""
    o = np.empty_like(a, dtype="f4")
    o[:, 0], o[:, 1], o[:, 2] = a[:, 0], a[:, 2], -a[:, 1]
    return o


def sort_cells(pos, idx):
    """三角形を区画（DRAW_CELL m 四方）ごとに並べ替える。→ (並べ替えた頂点番号, 区画の表, レイキャスト用のまとまり)
    区画の表 = (頂点番号のはじめの位置, 個数, 箱の最小, 箱の最大)。描画距離より遠い区画を描かずに済ませるのに使う。
    三角形は 1 つめの頂点がある区画に入れる。同じ区画の中の順番は元のまま（重なった面の見え方を変えない）"""
    tri = idx.reshape(-1, 3)
    n = len(tri)
    if n == 0:
        return idx, None, []
    x, z = pos[:, 0], pos[:, 2]
    x0, z0 = float(x.min()), float(z.min())
    nx = int((float(x.max()) - x0) // DRAW_CELL) + 1
    nz = int((float(z.max()) - z0) // DRAW_CELL) + 1
    if nx * nz > 1 and n >= 64:
        vkey = np.clip((z - z0) // DRAW_CELL, 0, nz - 1).astype(np.int32) * nx \
            + np.clip((x - x0) // DRAW_CELL, 0, nx - 1).astype(np.int32)
        if nx * nz <= 65536:
            vkey = vkey.astype(np.uint16)            # 16 ビットなら並べ替えが速い
        key = vkey[tri[:, 0]]
        order = np.argsort(key, kind="stable")
        tri, key = tri[order], key[order]
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    else:
        starts = np.zeros(1, np.int64)
    counts = np.diff(np.r_[starts, n])
    cs = np.arange(0, n, RAY_CHUNK)                  # レイキャスト用: 三角形のまとまりごとの境界箱
    mn, mx = np.full((len(starts), 3), np.inf, "f4"), np.full((len(starts), 3), -np.inf, "f4")
    cmn, cmx = np.full((len(cs), 3), np.inf, "f4"), np.full((len(cs), 3), -np.inf, "f4")
    for k in range(3):
        p = pos[tri[:, k]]
        mn = np.minimum(mn, np.minimum.reduceat(p, starts, axis=0))
        mx = np.maximum(mx, np.maximum.reduceat(p, starts, axis=0))
        cmn = np.minimum(cmn, np.minimum.reduceat(p, cs, axis=0))
        cmx = np.maximum(cmx, np.maximum.reduceat(p, cs, axis=0))
    chunks = [(int(c), int(min(c + RAY_CHUNK, n)), cmn[i], cmx[i]) for i, c in enumerate(cs)]
    return np.ascontiguousarray(tri.reshape(-1), "u4"), (starts * 3, counts * 3, mn, mx), chunks


def _lattice(ix, iz, seed):
    """格子点ごとの乱数（0〜1）"""
    h = (ix & 0xFFFFFFFF).astype(np.uint32) * np.uint32(374761393) + (iz & 0xFFFFFFFF).astype(np.uint32) * np.uint32(668265263) \
        + np.uint32((seed * 1442695041) & 0xFFFFFFFF)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h ^= h >> np.uint32(16)
    return h.astype("f8") / 4294967295.0


def _vnoise(x, z, scale, seed):
    """なめらかな乱数（0〜1）。位置だけで決まるので、となり合う区間の継ぎ目で値がそろう"""
    x, z = x * scale, z * scale
    fx, fz = np.floor(x), np.floor(z)
    ix, iz = fx.astype(np.int64), fz.astype(np.int64)
    tx, tz = x - fx, z - fz
    tx, tz = tx * tx * (3 - 2 * tx), tz * tz * (3 - 2 * tz)
    a, b = _lattice(ix, iz, seed), _lattice(ix + 1, iz, seed)
    c, d = _lattice(ix, iz + 1, seed), _lattice(ix + 1, iz + 1, seed)
    return (a * (1 - tx) + b * tx) * (1 - tz) + (c * (1 - tx) + d * tx) * tz


def build_banks(pos, nor, idx, mat, mat_b, cross=None):
    """除雪した雪の山（道路わきの雪堤）を作る。縁石の車道側の面に沿って、車道の端から歩道の端にかけて盛る。
    出入り口のように所々で途切れ、横断歩道（cross = その頂点の位置）の前は空ける。
    → {"pos", "nor", "col", "uv", "idx", "cells"}（GL 座標。pos は山のすそ、uv.x = その点の山の高さ m）/ 作れなければ None"""
    tri = idx.reshape(-1, 3)
    n0 = nor[tri[:, 0]]
    sel = np.abs(n0[:, 1]) < 0.3
    tri, n0 = tri[sel], n0[sel]
    if len(tri) == 0 or mat is None:
        return None
    P = pos[tri].astype("f8")                                  # (n, 3, 3)
    a = P[:, 0]
    d1 = np.hypot(P[:, 1, 0] - a[:, 0], P[:, 1, 2] - a[:, 2])
    d2 = np.hypot(P[:, 2, 0] - a[:, 0], P[:, 2, 2] - a[:, 2])
    b = np.where((d1 >= d2)[:, None], P[:, 1], P[:, 2])        # 面の下の辺の、もう一方の端
    yb, yt = P[:, :, 1].min(1), P[:, :, 1].max(1)
    nl = np.hypot(n0[:, 0], n0[:, 2])
    nh = np.column_stack([n0[:, 0], n0[:, 2]]).astype("f8") / np.maximum(nl, 1e-6)[:, None]
    L = np.hypot(b[:, 0] - a[:, 0], b[:, 2] - a[:, 2])
    ok = (L > 0.05) & (yt - yb > 0.03) & (yt - yb < 0.6)
    # 1 つの面は三角形 2 枚 → 両端の位置が同じものを 1 本にまとめる
    sw = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 2] > b[:, 2]))
    p0, p1 = np.where(sw[:, None], b, a), np.where(sw[:, None], a, b)
    q = np.round(np.column_stack([p0[:, 0], p0[:, 2], p1[:, 0], p1[:, 2], nh * 2]) * [100, 100, 100, 100, 1, 1]).astype(np.int64)
    key = np.zeros(len(q), np.int64)
    for k, mul in enumerate((73856093, 19349663, 83492791, 2971215073, 433494437, 39916801)):
        key ^= q[:, k] * mul
    _, first = np.unique(key, return_index=True)
    keep = np.zeros(len(q), bool)
    keep[first] = True
    ok &= keep
    # 車道に面した縁石だけ（面の前が車道・駐車場で、後ろは歩道など）
    x0, y0, x1, y1 = mat_b
    H, W = mat.shape

    def mat_at(x, z):
        u = np.clip(((x - x0) / (x1 - x0) * W).astype(np.int64), 0, W - 1)
        v = np.clip(((y1 + z) / (y1 - y0) * H).astype(np.int64), 0, H - 1)
        return mat[v, u]
    mx, mz = (a[:, 0] + b[:, 0]) / 2, (a[:, 2] + b[:, 2]) / 2
    front = mat_at(mx + nh[:, 0] * 0.8, mz + nh[:, 1] * 0.8)
    back = mat_at(mx - nh[:, 0] * 0.8, mz - nh[:, 1] * 0.8)
    ok &= np.isin(front, (1, 8)) & ~np.isin(back, (1, 8))
    a, b, yb, yt, nh, L = a[ok], b[ok], yb[ok], yt[ok], nh[ok], L[ok]
    if len(a) == 0:
        return None
    # 曲がり角ですき間が開かないよう、端の点では、となりの区間と張り出す向きをそろえる（向きの平均）
    ends = np.round(np.concatenate([a[:, [0, 2]], b[:, [0, 2]]]) * 100).astype(np.int64)
    _, inv = np.unique(ends[:, 0] * 2000003 + ends[:, 1], return_inverse=True)
    acc = np.zeros((int(inv.max()) + 1, 2))
    np.add.at(acc, inv, np.concatenate([nh, nh]))
    avg = acc[inv]
    ln = np.hypot(avg[:, 0], avg[:, 1])
    both = np.concatenate([nh, nh])
    avg = np.where((ln > 0.6)[:, None], avg / np.maximum(ln, 1e-6)[:, None], both)      # 向きが大きく違う（鋭い角）ときは、そのまま
    na, nb = avg[:len(a)], avg[len(a):]
    # 長い区間は 2.6 m ごとに区切る（山の高さを細かく変えるため）
    k = np.maximum(np.ceil(L / 2.6), 1).astype(np.int64)
    rep = np.repeat(np.arange(len(a)), k)
    j = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
    kk = k[rep].astype("f8")
    t0, t1 = j / kk, (j + 1) / kk
    ax, az, bx, bz = a[rep, 0], a[rep, 2], b[rep, 0], b[rep, 2]
    ex = np.stack([ax + (bx - ax) * t0, ax + (bx - ax) * t1], 1)          # (m, 2) 区間の両端
    ez = np.stack([az + (bz - az) * t0, az + (bz - az) * t1], 1)
    # 山の高さ: 山のある区間・ない区間 × 山ごとのでこぼこ
    # 山はほぼ続いていて、出入り口のような短い切れ目が所々にある。高さは場所ごとにゆるやかに変わる
    h = np.clip((_vnoise(ex, ez, 1 / 6.5, 3) - 0.17) / 0.13, 0, 1)
    h = h * h * (3 - 2 * h) * (0.58 + 0.42 * _vnoise(ex, ez, 1 / 21.0, 1)) * (0.42 + 0.78 * _vnoise(ex, ez, 1 / 3.1, 2)) * 1.12
    if cross is not None and len(cross):
        # 横断歩道の前（4 m 四方のマスで見て、となりのマスまで）は空ける
        cs = 3.0
        cx0, cz0 = float(cross[:, 0].min()) - cs * 2, float(cross[:, 2].min()) - cs * 2
        gw = int((float(cross[:, 0].max()) - cx0) / cs) + 3
        gh = int((float(cross[:, 2].max()) - cz0) / cs) + 3
        if gw * gh <= 40_000_000:
            mask = np.zeros((gh, gw), bool)
            mask[((cross[:, 2] - cz0) / cs).astype(np.int64), ((cross[:, 0] - cx0) / cs).astype(np.int64)] = True
            m2 = mask.copy()
            m2[1:] |= mask[:-1]
            m2[:-1] |= mask[1:]
            mask = m2.copy()
            mask[:, 1:] |= m2[:, :-1]
            mask[:, :-1] |= m2[:, 1:]
            ci = np.clip(((ex - cx0) / cs).astype(np.int64), 0, gw - 1)
            cj = np.clip(((ez - cz0) / cs).astype(np.int64), 0, gh - 1)
            h = np.where(mask[cj, ci], 0.0, h)
    use = h.max(1) > 0.06
    if not use.any():
        return None
    ex, ez, h, rep = ex[use], ez[use], h[use], rep[use]
    m = len(rep)
    tt = np.stack([t0, t1], 1)[use]                              # 区間の中での位置（0 = 端 a, 1 = 端 b）
    nx = na[rep, 0][:, None] * (1 - tt) + nb[rep, 0][:, None] * tt
    nz = na[rep, 1][:, None] * (1 - tt) + nb[rep, 1][:, None] * tt
    nn = np.maximum(np.hypot(nx, nz), 1e-6)
    nx, nz = nx / nn, nz / nn
    yb2, yt2 = yb[rep][:, None], yt[rep][:, None]
    wid = 0.55 + 0.45 * np.minimum(h, 1.0)                      # 低い山は幅も狭い
    # 断面: 車道側のすそ → 肩 → てっぺん → 歩道側のすそ（off = 車道側への張り出し m, hf = 高さの割合, up = 法線の上向き成分）
    prof = ((0.75, 0.0, 0.66, (150, 146, 140)), (0.28, 0.78, 0.83, (198, 198, 197)),
            (-0.45, 1.0, 0.97, (236, 238, 242)), (-1.20, 0.0, 0.78, (230, 233, 239)))
    pos_o = np.empty((m, 2, 4, 3), "f4")
    nor_o = np.empty((m, 2, 4, 3), "f4")
    col_o = np.empty((m, 2, 4, 4), "u1")
    uv_o = np.zeros((m, 2, 4, 2), "f4")
    for pi, (off, hf, up, rgb) in enumerate(prof):
        o = off * wid
        pos_o[:, :, pi, 0] = ex + nx * o
        pos_o[:, :, pi, 2] = ez + nz * o
        pos_o[:, :, pi, 1] = (yb2 if off > 0 else yt2) - (0.03 if hf == 0.0 else 0.0)
        side = math.sqrt(max(1 - up * up, 0.0)) * (1.0 if off > 0 else -1.0)
        nor_o[:, :, pi, 0] = nx * side
        nor_o[:, :, pi, 2] = nz * side
        nor_o[:, :, pi, 1] = up
        col_o[:, :, pi, :3] = rgb
        col_o[:, :, pi, 3] = 255
        uv_o[:, :, pi, 0] = h * hf
    base = (np.arange(m, dtype=np.int64) * 8)[:, None]
    quad = np.array([0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2, 2, 6, 7, 2, 7, 3], np.int64)[None, :]     # 端 0 = 0〜3, 端 1 = 4〜7
    idx_o = np.ascontiguousarray((base + quad).reshape(-1), "u4")
    pos_o = pos_o.reshape(-1, 3)
    idx_o, cells, _ = sort_cells(pos_o, idx_o)
    return {"pos": pos_o, "nor": nor_o.reshape(-1, 3), "col": col_o.reshape(-1, 4), "uv": uv_o.reshape(-1, 2),
            "idx": idx_o, "cells": cells}


# ======================================================================= 読み込み（別スレッドで実行できる部分）
class Prepared:
    """GPU へ送る直前まで準備した地図データ"""


def prepare(path, progress=lambda msg: None, compress=False):
    """地図ファイルを読み、GPU へ渡せる形に整える（読み込みスレッドで呼ぶ）。
    compress=True なら大きな写真を先に S3TC へ圧縮しておく（GPU が対応しているときだけ渡すこと）。"""
    t0 = time.time()
    progress("ファイルを読み込み中…")
    # 大きい地図では MESH・SURF の展開時間が長い。順番は維持して並行処理する。
    workers = min(6,os.cpu_count() or 1) if os.path.getsize(path)>256*1024*1024 else 1
    tm = TM3DFile.load(path,workers=workers)
    P = Prepared()
    P.path, P.tm = path, tm
    P.name = os.path.basename(path)
    P.meta = tm.meta or {}
    P.origin = tm.origin
    P.sapporo = "sapporo_detail" in P.meta
    P.sky = sky_enabled(P.meta, P.origin) or P.sapporo
    P.cars = None
    # テクスチャの展開（並列）
    nm = P.meta.get("night") or {}
    rgba_ids = {nm.get("lightmap")} if nm else set()
    st = P.meta.get("style") or {}
    mat_id = st.get("ground_mat")      # 地面の材質の番号（補間も圧縮もしない）
    shore_id = st.get("water_shore")

    ncpu = os.cpu_count() or 4
    pool2 = ThreadPoolExecutor(max_workers=max(2, min(16, ncpu - 2)))    # 圧縮用（画像を帯に分けて並列に）

    big_gate = threading.Semaphore(3)     # 大きな写真を同時に広げる数（メモリの使いすぎを防ぐ）

    def decode(item):
        tid, (fmt, data) = item
        im = Image.open(io.BytesIO(data))
        if tid == mat_id or tid == shore_id:
            return tid, (im.size, 1, im.convert("L").tobytes(), None)
        mode = "RGBA" if (fmt == 2 and (tid in rgba_ids or im.mode in ("RGBA", "LA"))) else "RGB"
        size = im.size
        if max(size) < 2048:
            return tid, (size, len(mode), im.convert(mode).tobytes(), None)
        with big_gate:
            if im.mode != mode:
                im = im.convert(mode)
            raw = im.tobytes()
            del im
            if compress and mode == "RGB" and tid not in rgba_ids:
                return tid, (size, 3, None, bc1.encode_mipchain(size, raw, pool2, detail=P.sapporo))
            return tid, (size, len(mode), raw, None)

    P.textures = {}
    items = list(tm.textures.items())
    with ThreadPoolExecutor(max_workers=min(8, ncpu)) as ex:
        # 画像の展開と並行する。元の地図・描画順・当たり判定の配列は書き換えない。
        reflect = P.sapporo or (P.sky and sky_option(P.meta, "reflection"))
        reflect_job = ex.submit(reflection_grid.prepare, tm) if reflect else None
        for k, (tid, img) in enumerate(ex.map(decode, items), 1):
            P.textures[tid] = img
            progress(f"テクスチャ展開中 {k}/{len(items)}")
    pool2.shutdown()
    try:
        P.reflection = reflect_job.result() if reflect_job else None
    except MemoryError:
        P.reflection = None
    # メッシュ
    progress("形状を準備中…")
    P.meshes = []
    bmin, bmax = np.full(3, np.inf), np.full(3, -np.inf)
    terrain_extent = 0.0
    nfeat = max((f["id"] for f in tm.features), default=0) + 1
    fmin, fmax = np.full(nfeat, np.inf, "f4"), np.full(nfeat, -np.inf, "f4")   # 建物ごとの足元・てっぺんの高さ
    pool3 = ThreadPoolExecutor(max_workers=max(2, min(8, ncpu)))      # 区画ごとの並べ替え（大きなメッシュを並列に）
    bank_job, cross_pos = None, []
    P.heightfields = [(hf.bounds, np.asarray(hf.heights, "f4")) for hf in tm.heightfields]
    water_planes = []
    P.fountains = []
    P.bridge_lamps = None
    P.trees = None
    P.footings = None
    tree_job = None
    adjusted_bank = None
    cground, cjobs, t1 = collide.ground_fn(P.heightfields), [], time.time()     # 歩行モードの当たり判定（並行して作る）
    surf = {sf.mesh: sf for sf in getattr(tm, "surfaces", [])}       # 頂点ごとの材質と焼き込んだ光（v1.2）
    P.surf_count = 0
    for mi, m in enumerate(tm.meshes):
        pos = to_gl(m.positions)
        if m.layer == 1 and m.features is not None and len(pos):
            fi = np.minimum(m.features.astype(np.int64), nfeat - 1)
            np.minimum.at(fmin, fi, pos[:, 1])
            np.maximum.at(fmax, fi, pos[:, 1])
        d = {"name": m.name, "layer": m.layer, "texture": m.texture, "pos": pos,
             "nor": to_gl(m.normals) if m.normals is not None else None,
             "col": np.ascontiguousarray(m.colors) if m.colors is not None else None,
             "uv": np.ascontiguousarray(m.uvs, "f4") if m.uvs is not None else None,
             "feat": m.features.astype("f4") if m.features is not None else None,
             "feat_u": m.features, "idx": np.ascontiguousarray(m.indices, "u4")}
        levels = None
        if P.sapporo and m.layer == 7:
            levels = water.level_terrain(pos, d["nor"], P.heightfields, P.textures.get(mat_id),
                                         st.get("ground_bounds"),P.textures.get(shore_id))
            if levels is not None and len(levels[0]):
                water_planes.append(levels[0])
                adjusted_bank = levels[2]
                cground = collide.ground_fn(P.heightfields)
        elif adjusted_bank is not None:
            adjusted_bank.move(d)
        if P.sapporo and m.layer == 4:
            basins = water.basins(pos, d["col"])
            sources = fountains.emitters(basins, pos, d["col"])
            P.fountains.extend(sources)
            if sources:
                water_planes.append(np.asarray([source[0] for source in sources]))
            else:
                water_planes.append(basins)
        if P.sapporo and m.name == "ベンチ" and d["uv"] is None:
            d["uv"] = bench_uv(pos)
        sf = surf.get(mi)
        d["smat"] = d["slit"] = None
        if sf is not None and len(pos):
            if sf.material is not None and len(sf.material) == len(pos):
                d["smat"] = np.ascontiguousarray(sf.material)
            if sf.light is not None and len(sf.light) == len(pos):
                d["slit"] = np.ascontiguousarray(sf.light)
            P.surf_count += int(d["smat"] is not None or d["slit"] is not None)
        if P.sapporo and m.layer == 5:
            tree_job = pool3.submit(foliage.crowns, d)
        if P.sapporo and m.layer == 9 and m.name == vehicles.NAME and P.cars is None:
            P.cars = vehicles.identify(d)
            d["fleet"] = P.cars is not None
        if levels is not None:
            water.refine_shore(d, levels[1], P.textures.get(shore_id), P.meta["style"]["ground_bounds"])
            if st.get("water_flow") in P.textures and shore_id in P.textures:
                d["pond_mask"] = levels[1]
            pos = d["pos"]
        extra = None
        if P.sapporo and m.name == "高架橋":
            extra, P.bridge_lamps = bridges.details(d,P.textures.get(mat_id),st.get("ground_bounds"),cground)
        if len(pos):
            if m.layer == 7:
                terrain_extent = max(terrain_extent, float(np.abs(pos[:, [0, 2]]).max()))
            else:
                bmin = np.minimum(bmin, pos.min(0))
                bmax = np.maximum(bmax, pos.max(0))
            d["job"] = pool3.submit(sort_cells, pos, d["idx"])     # 描画距離で切り分けられるよう、区画ごとに並べる
            cjobs += collide.submit(pool3, m.layer, pos, d["nor"], d["col"], d["idx"], cground)
            if m.layer == 3:
                cross_pos.append(pos)
            if m.layer == 12 and d["nor"] is not None and bank_job is None and mat_id in P.textures:
                bank_job = (pos, d["nor"], d["idx"])              # 縁石 → 除雪の雪山のもと
            d["bmin"], d["bmax"] = pos.min(0), pos.max(0)
        else:
            d["chunks"], d["bmin"], d["bmax"] = [], np.zeros(3), np.zeros(3)
        P.meshes.append(d)
        if extra is not None:
            P.footings = extra.get("footings")
            extra["job"] = pool3.submit(sort_cells,extra["pos"],extra["idx"])
            P.meshes.append(extra)
    P.water_planes = np.vstack(water_planes) if water_planes else None
    P.banks = None
    if bank_job is not None:
        try:
            (mw, mh), _n, raw, _c = P.textures[mat_id]
            mat = np.frombuffer(raw, np.uint8).reshape(mh, mw)
            bank_job = pool3.submit(build_banks, *bank_job, mat, tuple(float(v) for v in st.get("ground_bounds") or (0, 0, 1, 1)),
                                    np.concatenate(cross_pos) if cross_pos else None)
        except Exception:  # noqa: BLE001
            bank_job = None
    for d in P.meshes:
        if "job" in d:
            d["idx"], d["cells"], d["chunks"] = d.pop("job").result()
    if bank_job is not None:
        try:
            P.banks = bank_job.result()
        except Exception:  # noqa: BLE001  （雪山が作れなくても、地図は開く）
            P.banks = None
    # 歩行モードの当たり判定（建物の壁・木の幹・車・柱・ベンチ・雪山・水面）
    progress("当たり判定を準備中…")
    try:
        cmat, cmat_b = None, None
        if mat_id in P.textures:
            (mw, mh), _n, raw, _c = P.textures[mat_id]
            cmat = np.frombuffer(raw, np.uint8).reshape(mh, mw)
            cmat_b = tuple(float(v) for v in (P.meta.get("style") or {}).get("ground_bounds") or (0, 0, 1, 1))
        P.coll = collide.assemble([j.result() for j in cjobs], cground, P.banks, cmat, cmat_b)
        P.coll.stats["ms"] = (time.time() - t1) * 1000
    except Exception:  # noqa: BLE001  （当たり判定が作れなくても、地図は開く）
        P.coll = None
    pool3.shutdown()
    if tree_job is not None:
        P.trees = tree_job.result()
    if P.reflection is not None:
        try:
            P.reflection = reflection_grid.pack(P.reflection, P.trees, P.cars)
        except MemoryError:
            P.reflection = None
    # 不透明 → 地表に重ねるもの の順
    P.meshes.sort(key=lambda d: d["layer"] in OVERLAY)
    P.has_terrain = any(d["layer"] == 7 for d in P.meshes)
    P.grounds = [] if P.has_terrain else sorted(tm.grounds, key=lambda g: g.elevation)
    if not np.isfinite(bmin[0]):
        bmin, bmax = np.array([-200, 0, -200.0]), np.array([200, 50, 200.0])
    b = P.meta.get("bounds")
    if b and len(b) == 4:
        bmin = np.array([b[0], bmin[1], -b[3]])
        bmax = np.array([b[2], bmax[1], -b[1]])
    P.bmin, P.bmax, P.terrain_extent = bmin, bmax, terrain_extent
    # 夜の光点
    g = nm.get("glow") or []
    if g:
        a = np.asarray(g, "f4").reshape(-1, 8)
        P.glow = np.ascontiguousarray(np.column_stack([a[:, 0], a[:, 2], -a[:, 1], a[:, 3:6] / 255, a[:, 6:8]]), "f4")
        if adjusted_bank is not None:
            P.glow[:,1] += adjusted_bank.delta(P.glow)
        vehicles.align_glow(P.cars,P.glow)
    else:
        P.glow = None
    P.features = {f["id"]: f for f in tm.features}
    # 建物ごとの情報テクスチャ（R: 夜の分類, G: 高さ m, B: 足元の高さ, A: 1 = あり）。1024 列
    rows = (nfeat + 1023) // 1024
    ft = np.zeros((rows * 1024, 4), "f4")
    for fid, f in P.features.items():
        if not np.isfinite(fmin[fid]):
            continue
        try:
            h = float(f.get("height") or 0)
        except (TypeError, ValueError):
            h = 0.0
        finish = SAPPORO_FINISH.get(f.get("name"), 1) if P.sapporo else 1
        ft[fid] = (int(f.get("light") or 0), max(h, float(fmax[fid] - fmin[fid])), float(fmin[fid]), finish)
    P.feat_tex = ((1024, rows), ft.tobytes())
    # 窓割りの表（1 件 = 3 画素）: 1〜170 は地図が決めた番号、256 + 建物 ID はその建物の窓割り
    nst = 256 + nfeat + 1
    frows = (nst * 3 + 1023) // 1024
    fc = np.zeros((frows * 1024, 4), "f4")
    for i, st in enumerate(tm.meta.get("facade_styles") or []):
        if i < 170 and st and len(st) == 12:
            fc[(i + 1) * 3:(i + 1) * 3 + 3] = np.asarray(st, "f4").reshape(3, 4)
    for fid, f in P.features.items():
        st = f.get("facade")
        if st and len(st) == 12 and fid < nfeat:
            fc[(256 + fid) * 3:(256 + fid) * 3 + 3] = np.asarray(st, "f4").reshape(3, 4)
    P.fac_tex = ((1024, frows), fc.tobytes())
    P.sign_tex = {d["texture"] for d in P.meshes if d["layer"] == 10 and d["texture"]}
    P.pois = tm.pois
    P.pins = tm.pins
    P.load_ms = (time.time() - t0) * 1000
    return P


def save_with_pins(src, dst, pins):
    """PINS チャンクだけを差し替えて書き出す（ほかのチャンクはそのままコピー）"""
    import json
    with open(src, "rb") as f:
        data = f.read()
    (count,) = struct.unpack_from("<I", data, 36)
    parts, off, kept = [bytearray(data[:64])], 64, 0
    for _ in range(count):
        typ = data[off:off + 4]
        (ln,) = struct.unpack_from("<Q", data, off + 8)
        end = off + 16 + ln + 4
        if typ != b"PINS":
            parts.append(data[off:end])
            kept += 1
        off = end
    if pins:
        payload = json.dumps(pins, ensure_ascii=False).encode()
        parts.append(b"PINS" + struct.pack("<IQ", 0, len(payload)) + payload +
                     struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF))
        kept += 1
    struct.pack_into("<I", parts[0], 36, kept)
    if struct.unpack_from("<H", parts[0], 6)[0] < 1:
        struct.pack_into("<H", parts[0], 6, 1)
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        for p in parts:
            f.write(p)
    os.replace(tmp, dst)


# グラフィックの設定（5 段階）。scale = 画面の何倍の解像度で描くか / msaa = 輪郭をなめらかにする点の数 /
# shadow = 影の絵の 1 辺（画素）/ pcf = 影の縁をぼかす範囲 / ao = 隅の陰 / detail = 地面の細部を描く距離の倍率 /
# aniso = 斜めから見た写真の鮮明さ
QUALITY = (
    {"key": "low", "name": "低", "scale": 0.8, "msaa": 2, "shadow": 1024, "pcf": 0, "ao": False, "detail": 0.4, "aniso": 2.0, "ssr": 14, "precip": 0.45},
    {"key": "mid", "name": "中", "scale": 1.0, "msaa": 2, "shadow": 2048, "pcf": 1, "ao": False, "detail": 0.7, "aniso": 4.0, "ssr": 22, "precip": 0.7},
    {"key": "high", "name": "高", "scale": 1.0, "msaa": 4, "shadow": 4096, "pcf": 1, "ao": True, "detail": 1.0, "aniso": 16.0, "ssr": 32, "precip": 1.0},
    {"key": "ultra", "name": "超高", "scale": 1.0, "msaa": 8, "shadow": 6144, "pcf": 2, "ao": True, "detail": 1.25, "aniso": 16.0, "ssr": 44, "precip": 1.3},
    {"key": "max", "name": "最高", "scale": 1.5, "msaa": 4, "shadow": 8192, "pcf": 2, "ao": True, "detail": 1.5, "aniso": 16.0, "ssr": 56, "precip": 1.6},
)
QUALITY_DEFAULT = 2
WEATHERS = ("clear", "rain", "snow")          # 天気: 晴れ・雨・雪
# 天気が変わるときの速さ（1 秒あたり。増えるとき, 減るとき）… 雨が上がっても、路面はしばらく濡れている
WX_RATE = {"oc": (0.7, 0.7), "wet": (0.45, 0.10), "rain": (1.2, 1.2), "fall": (0.8, 0.8), "cover": (0.4, 0.4)}
# シェーダー（描画のリアルさ。5 段階）。グラフィックの設定が「どれだけ細かく描くか」なのに対して、
# こちらは「光をどこまで本物らしく計算するか」を決める。feat = その段階の特徴（設定画面と README に載せる）
SHADERS = (
    {"key": "simple", "name": "簡易", "title": "シンプル",
     "note": "太陽の向きによる明暗だけで描く、もっとも軽いシェーダーです。",
     "feat": ("面の向きによる明暗だけ（建物の影は落ちない）", "反射・光のにじみ・隅の陰なし",
              "地面の凹凸の陰影なし", "濡れた路面は空の色だけを映す")},
    {"key": "basic", "name": "基本", "title": "ベーシック",
     "note": "影と空の映り込みが付く、軽めのシェーダーです。",
     "feat": ("建物や木の影が落ちる", "地面の凹凸に陰影が付く", "窓ガラス・車・水面に空の色が映る",
              "明るい光がにじむ（ブルーム）")},
    {"key": "standard", "name": "標準", "title": "スタンダード",
     "note": "3.8 までと同じ見た目の、標準のシェーダーです。",
     "feat": ("「基本」の内容すべて", "物どうしが接する隅に陰が付く（グラフィック「高」以上）",
              "濡れた路面に、街並みや明かりが映り込む")},
    {"key": "real", "name": "リアル", "title": "リアル",
     "note": "空・太陽・反射を、光の性質に沿って計算するシェーダーです。",
     "feat": ("大気の散乱をまねた空（地平線のかすみ・太陽の光の輪・朝夕の染まり）", "まぶしい太陽の円盤と月、立体感のある雲",
              "ガラスの壁・車・水面に、向かいの建物や空が映る", "太陽の照り返し（路面・屋根・ガラス。面のなめらかさで変わる）",
              "日かげの青み、地面からの照り返し、遠くの青いかすみ")},
    {"key": "photo", "name": "写実", "title": "フォトリアル",
     "note": "カメラで撮ったような光の効果まで加える、もっとも重いシェーダーです。",
     "feat": ("「リアル」の内容すべて", "建物のすき間からさす太陽の光の筋", "レンズに入った太陽の光（フレア）",
              "流れる雲の影が街に落ちる", "フィルム調の階調、より遠くまでたどる反射")},
)
SHADER_DEFAULT = 3
# 雪景色の設定。amount = 雪の量（0 少なめ・1 ふつう・2 多め）/ road = 車道（0 圧雪・1 まだら・2 除雪済み）/
# walk = 歩道も除雪 / roof = 屋根の雪 / trees = 木を冬の姿に / ice = 水面の氷 / banks = 除雪した雪の山
SNOW_DEFAULT = {"amount": 1, "road": 1, "walk": False, "roof": True, "trees": True, "ice": True, "banks": True}
SNOW_AMOUNT = (0.6, 1.0, 1.4)          # シェーダーへ渡す雪の量
BANK_SCALE = (0.55, 1.0, 1.6)          # 雪の量ごとの、雪山の高さの倍率
BANK_RANGE = 700.0                     # 雪山を描く距離（m）
MAX_SCENE_PIXELS = 14_000_000        # 拡大して描くときの上限（4K の画面で VRAM を使いすぎないように）


# ======================================================================= 描画エンジン
class Renderer:
    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.prog_main = ctx.program(vertex_shader=shaders.mainVS, fragment_shader=shaders.mainFS)
        self.prog_depth = ctx.program(vertex_shader=shaders.depthVS, fragment_shader=shaders.depthFS)
        self.prog_sky = ctx.program(vertex_shader=shaders.skyVS, fragment_shader=shaders.skyFS)
        self.prog_glow = ctx.program(vertex_shader=shaders.glowVS, fragment_shader=shaders.glowFS)
        self.sky_vao = ctx.vertex_array(self.prog_sky, [])
        self.prog_wet = ctx.program(vertex_shader=shaders.postVS, fragment_shader=shaders.wetFS)        # 濡れた地面の映り込み
        self.wet_vao = ctx.vertex_array(self.prog_wet, [])
        self.prog_gloss = ctx.program(vertex_shader=shaders.postVS, fragment_shader=sapporo_shaders.GLOSS)
        self.gloss_vao = ctx.vertex_array(self.prog_gloss, [])
        self.prog_precip = ctx.program(vertex_shader=shaders.precipVS, fragment_shader=shaders.precipFS)   # 雨粒・雪片
        self.precip_vao = ctx.vertex_array(self.prog_precip, [])
        self.quality = QUALITY_DEFAULT
        self.q = dict(QUALITY[self.quality])
        self.shadow_tex = self.shadow_fbo = None
        self._make_shadow(self.q["shadow"])
        # 写真の圧縮（S3TC）に対応しているか。対応していなければ無圧縮で持つ
        self.compress_ok = (os.environ.get("TM3D_NO_COMPRESS") != "1" and sys.platform == "win32"
                            and "GL_EXT_texture_compression_s3tc" in ctx.extensions)
        self.prog_down = ctx.program(vertex_shader=shaders.postVS, fragment_shader=shaders.downFS)
        self.prog_up = ctx.program(vertex_shader=shaders.postVS, fragment_shader=shaders.upFS)
        self.prog_comp = ctx.program(vertex_shader=shaders.postVS, fragment_shader=shaders.compFS)
        self.prog_ao = ctx.program(vertex_shader=shaders.postVS, fragment_shader=shaders.aoFS)
        self.prog_aoblur = ctx.program(vertex_shader=shaders.postVS, fragment_shader=shaders.aoBlurFS)
        self.prog_rays = ctx.program(vertex_shader=shaders.postVS, fragment_shader=shaders.raysFS)       # 太陽の光の筋
        self.prog_meter = ctx.program(vertex_shader=shaders.postVS, fragment_shader=sky_shaders.METER_FS)
        self.post_vao = {k: ctx.vertex_array(getattr(self, "prog_" + k), [])
                         for k in ("down", "up", "comp", "ao", "aoblur", "rays", "meter")}
        self.ao_on = os.environ.get("TM3D_NO_AO") != "1"
        self.targets = None
        self.bloom_on = True
        self.shadow_c, self.shadow_R, self.shadow_bias = np.zeros(3), 1.0, 0.0004
        self.no_light = ctx.texture((1, 1), 4, bytes([0, 0, 0, 120]))
        self.no_light.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.build_pin_geometry()
        self.t0 = time.time()
        self.tick = .0
        self.map = None
        self.meshes, self.grounds, self.textures, self.clocks = [], [], {}, []
        self.glow = None
        self.layer_visible = {i: True for i in range(1, 12)}
        self.layer_visible.update({2: False, "ground": True, "labels": True, "bldgLabels": True})
        self.shadows_on = True
        self.windows_on = True
        self.draw_dist = float(DRAW_DEFAULT)            # 描画距離（m）。0 = 無制限
        self.cells, self._draw_cache = None, None
        self.weather = "clear"                          # 天気: clear = 晴れ, rain = 雨, snow = 雪
        self.snow_cover = False                         # 雪が積もった冬の景色にするか
        self.snow_opts = dict(SNOW_DEFAULT)             # 雪景色の設定（雪の量・車道・雪山など）
        self.shader = SHADER_DEFAULT                    # シェーダー（描画のリアルさ。0 = 簡易 … 4 = 写実）
        self.sway = 1.0                                 # 木の揺れの強さ（0 = 止める）
        self.bank_src, self.bank = None, None           # 除雪の雪山（元のデータ / GPU に載せたもの）
        # いまの空模様（0〜1。天気を変えると少しずつ移る）: 雲・路面の濡れ・雨脚・降る雪・積雪
        self.wx = {"oc": 0.0, "wet": 0.0, "rain": 0.0, "fall": 0.0, "cover": 0.0}
        self._sun = None
        self.sapporo = False
        self.reflection_tex = []
        self.reflection_grid = (0.0, 0.0, 0.0)
        self.hour = 14.0
        self.sky_date = celestial.DEFAULT_DATE
        self.cloudiness = .38
        self.star_intensity = 1.
        self.trails = 0
        self.sky_effect = "none"
        self.natural_disks = False
        self.flare_on = True
        self.tracking = None
        self._last_aim = None
        self.star_guide_enabled = False
        self.guide = self.make_star_labels = None
        self.fleet = None
        self.lens = 1
        self.night_hour = 22.0
        self.clock_follows_sky = True
        self.atmosphere = None
        self.aerial = None
        self.water = None
        self.wave_scale = 1.
        self.fountains = None
        self.foliage = None
        self.meadow = None
        self.lights = None
        self.precipitation = None
        self.detail_shadow = None
        self._winter_shadow = False
        self._water_draw_cache = None
        self._sky_key = None
        self._sky_hour = self._sky_switch = None
        self._sky_transition = None
        self.night = False
        self.night_t = 0.0
        self.selected = 0
        self.shadow_dirty = True
        self.mode = "orbit"
        self.orbit = {"target": [0.0, 0.0, 0.0], "yaw": 0.0, "pitch": 0.6, "dist": 400.0}
        self.walk = {"pos": [0.0, 1.6, 0.0], "yaw": 0.0, "pitch": 0.0}
        self.jump_h, self.jump_v = 0.0, 0.0              # 歩行中のジャンプ: 地面からの高さ（m）と上向きの速さ（m/s）
        self.coll = None                                # 歩行モードの当たり判定（collide.Collision）
        self.collide_on = True                          # 当たり判定を使う（False = すり抜ける）
        self.keys = set()
        self.pins = []
        self.pins_visible = True
        self.light_vp = np.eye(4)
        self.cam = None
        self.size = (1, 1)
        self.make_clock_texture = None    # UI 側が時計の画像（RGB bytes）を作る関数を設定する

    # ---------------------------------------------------------------- 補助
    @staticmethod
    def _set(prog, name, value):
        if name in prog:
            u = prog[name]
            if isinstance(value, (bytes, bytearray)):
                u.write(value)
            else:
                u.value = value

    def _mask(self, fbo, full):
        """描き込む成分を切り替える。full = False のとき、色（RGB）だけ描いて α と面の向きは変えない（光のにじみ・雨粒・雪片）"""
        if self.targets and fbo is self.targets["scene_ms"]:
            fbo.color_mask = [(True, True, True, full), (full, full, full, full)]
        else:
            fbo.color_mask = (True, True, True, full)

    def _make_shadow(self, size):
        ctx = self.ctx
        for o in (self.shadow_fbo, self.shadow_tex):
            if o is not None:
                o.release()
        size = int(min(size, ctx.info.get("GL_MAX_TEXTURE_SIZE", 4096)))
        while True:
            try:
                self.shadow_tex = ctx.depth_texture((size, size))
                break
            except Exception:  # noqa: BLE001  （VRAM が足りないときは小さくして作り直す）
                if size <= 1024:
                    raise
                size //= 2
        self.shadow_size = size
        self.shadow_tex.compare_func = "<="
        self.shadow_tex.repeat_x = self.shadow_tex.repeat_y = False
        self.shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)
        self.shadow_dirty = True

    def set_quality(self, level):
        """グラフィックの設定を切り替える（0 = 低 … 4 = 最高）。GL のコンテキストが有効なときに呼ぶ"""
        level = int(min(max(level, 0), len(QUALITY) - 1))
        self.quality = level
        self.q = dict(QUALITY[level])
        if self.q["shadow"] != self.shadow_size:
            self._make_shadow(self.q["shadow"])
        self._release_targets()                 # 次のフレームで、新しい解像度・点の数で作り直す
        self.bloom_on = True
        mat_id = getattr(self, "mat_id", None)
        for tid, t in self.textures.items():
            if tid != mat_id:
                try:
                    t.anisotropy = self.q["aniso"]
                except Exception:  # noqa: BLE001
                    pass

    def set_shader(self, level):
        """シェーダー（描画のリアルさ）を切り替える（0 = 簡易 … 4 = 写実）"""
        level = int(min(max(level, 0), len(SHADERS) - 1))
        if level != self.shader:
            self.shader = level
            self.shadow_dirty = True

    def render_size(self, w, h):
        """地図を描く解像度（画面の scale 倍）"""
        s = self.q["scale"]
        if s > 1.0:
            s = max(1.0, min(s, math.sqrt(MAX_SCENE_PIXELS / max(w * h, 1))))
        return max(int(round(w * s)), 1), max(int(round(h * s)), 1)

    def _texture(self, img, mip=True):
        (w, h), comps, data, levels = (tuple(img) + (None,))[:4]
        if levels is not None:
            # 写真（RGB）は S3TC(DXT1) に圧縮済み。そのまま GPU へ渡す（VRAM は無圧縮の 1/8）
            t = self.ctx.texture((4, 4), 3, None, internal_format=bc1.GL_COMPRESSED_RGB_S3TC_DXT1)
            bc1.upload(t.glo, levels)
        else:
            t = self.ctx.texture((w, h), comps, data, alignment=1)
            if mip:
                t.build_mipmaps()
        if mip:
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            try:
                t.anisotropy = self.q["aniso"]
            except Exception:  # noqa: BLE001
                pass
        else:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        t.repeat_x = t.repeat_y = False
        return t

    def dispose_map(self):
        if self.precipitation is not None:
            self.precipitation.release()
            self.precipitation = None
        if getattr(self, "fac_tex", None):
            self.fac_tex.release()
            self.fac_tex = None
        if self.aerial is not None:
            self.aerial.release()
            self.aerial = None
        if self.lights is not None:
            self.lights.release()
            self.lights = None
        if self.meadow is not None:
            self.meadow.release()
            self.meadow = None
        if self.detail_shadow is not None:
            self.detail_shadow.release()
            self.detail_shadow = None
        if self.foliage is not None:
            self.foliage.release()
            self.foliage = None
        if self.fountains is not None:
            self.fountains.release()
            self.fountains = None
        if self.water is not None:
            self.water.release()
            self.water = None
        self._water_draw_cache = None
        if self.guide is not None:
            self.guide.release()
            self.guide = None
        if self.fleet is not None:
            self.fleet.release()
            self.fleet = None
        if self.atmosphere is not None:
            self.atmosphere.release()
            self.atmosphere = None
        self._sky_key = self._sky_hour = self._sky_switch = self._sky_transition = None
        for m in self.meshes + self.grounds:
            if m.get("waves"):
                m["waves"].release()
            m["vao"].release()
            if "dvao" in m:
                m["dvao"].release()
            for b in m["bufs"]:
                b.release()
        for t in self.textures.values():
            t.release()
        for t in self.reflection_tex:
            t.release()
        self.reflection_tex = []
        self.reflection_grid = (0.0, 0.0, 0.0)
        self.sapporo = False
        for c in self.clocks:
            c["vao"].release()
            c["tex"].release()
            for b in c["bufs"]:
                b.release()
        if self.glow:
            self.glow["vao"].release()
            self.glow["buf"].release()
        if self.bank:
            self.bank["vao"].release()
            for b in self.bank["bufs"]:
                b.release()
        self.bank_src, self.bank = None, None
        self.coll = None
        self.meshes, self.grounds, self.textures, self.clocks, self.glow = [], [], {}, [], None
        self.cells, self._draw_cache = None, None
        self.map = None

    # ---------------------------------------------------------------- 地図を GPU へ
    def load(self, P: Prepared):
        ctx = self.ctx
        self.dispose_map()
        # self.sapporo は「空と光」（実際の太陽・月・星、街の映り込み、レンズフレア）を描くかどうか。
        # 札幌専用のモデルの作り込みは P.sapporo で分ける
        self.sapporo = P.sky
        if P.sapporo:
            celestial.set_location(*celestial.SAPPORO)
        elif P.sky:
            celestial.set_location(*P.origin[:3])
        self.selected = 0
        nm = P.meta.get("night") or {}
        light_id = nm.get("lightmap")
        st = P.meta.get("style") or {}                   # 地図の作り（新しい地図は建物・地面が「モデル」）
        self.styled = 1.0 if st.get("buildings") else 0.0
        # 2 = 地図の外側にも建物の形がある（地面に屋根の模様を描かない）
        self.ground_model = (2.0 if st.get("outer_buildings") else 1.0) if st.get("ground") else 0.0
        self.grid_rot = float(st.get("grid_rot") or 0.0)
        self.mat_id = st.get("ground_mat")
        self.mat_b = tuple(float(v) for v in (st.get("ground_bounds") or (0, 0, 1, 1)))
        self.flow_id = st.get("water_flow")         # 川の流れ（向き・岸からの距離・速さ）。地面の材質と同じ範囲
        self.shore_id = st.get("water_shore")
        ctx.error    # 以前のエラーを読み捨てる
        t_up = time.time()
        self.tex_bytes = 0
        for tid, img in P.textures.items():
            self.textures[tid] = self._texture(img, mip=(tid not in (self.mat_id, self.flow_id, self.shore_id)))
            if tid == st.get("ground_mat"):
                self.textures[tid].filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.tex_bytes += img[0][0] * img[0][1] * (0.5 if img[3] is not None else max(img[1], 4)) * 4 / 3
        ctx.finish()
        self.upload_ms = (time.time() - t_up) * 1000
        P.textures = None   # メモリを空ける
        for d in P.meshes:
            if d["pos"] is None or len(d["pos"]) == 0 or len(d["idx"]) == 0:
                continue                    # 中身のないメッシュ（小さな地図で、該当する物が 1 つもない層）
            bufs, content = [], []

            def attr(arr, fmt, name):
                b = ctx.buffer(np.ascontiguousarray(arr).tobytes())
                bufs.append(b)
                content.append((b, fmt, name))
            attr(d["pos"], "3f", "aPos")
            if d["nor"] is not None:
                attr(d["nor"], "3f", "aNor")
            if d["col"] is not None:
                attr(d["col"], "4f1", "aCol")
            if d["uv"] is not None:
                attr(d["uv"], "2f", "aUv")
            if d["feat"] is not None:
                attr(d["feat"], "1f", "aFeat")
            if d.get("smat") is not None:
                attr(d["smat"], "4f1", "aMat")
            if d.get("slit") is not None:
                attr(d["slit"], "4f1", "aSky")
            indices, groups = wavefield.group_surface(d)
            ib = ctx.buffer(indices.tobytes())
            bufs.append(ib)
            content = [c for c in content if c[2] in self.prog_main]
            vao = ctx.vertex_array(self.prog_main, content, index_buffer=ib, index_element_size=4)
            casters = [c for c in content if c[2] == "aPos" or (c[2] == "aCol" and d["layer"] == 5)
                       or (c[2] == "aUv" and d.get("fleet"))]
            dvao = ctx.vertex_array(self.prog_depth, casters, index_buffer=ib, index_element_size=4)
            self.meshes.append({
                "name": d["name"], "layer": d["layer"], "vao": vao, "dvao": dvao, "bufs": bufs,
                "patch": (ib, [c for c in content if c[2] in ("aPos","aCol","aSky")]),
                "waves": wavefield.Patches(groups) if groups else None,
                "tex": self.textures.get(d["texture"]) if d["texture"] else None,
                "has": (float(d["nor"] is not None), float(d["col"] is not None),
                        float(d["uv"] is not None), float(d["feat"] is not None)),
                "surf": (float(d.get("smat") is not None), float(d.get("slit") is not None)),
                "ray": d,
            })
            d["nor"] = d["col"] = d["uv"] = d["feat"] = d["smat"] = d["slit"] = None   # レイキャストに要るのは位置と番号だけ
        for g in P.grounds:
            tex = self.textures.get(g.texture_id)
            if tex is None:
                continue
            x0, y0, x1, y1 = g.bounds
            e = g.elevation
            pos = np.array([x0, e, -y1, x1, e, -y1, x1, e, -y0, x0, e, -y0], "f4")
            uv = np.array([0, 0, 1, 0, 1, 1, 0, 1], "f4")
            bp, bu, bi = ctx.buffer(pos.tobytes()), ctx.buffer(uv.tobytes()), ctx.buffer(np.array([0, 2, 1, 0, 3, 2], "u4").tobytes())
            vao = ctx.vertex_array(self.prog_main, [(bp, "3f", "aPos"), (bu, "2f", "aUv")], index_buffer=bi, index_element_size=4)
            self.grounds.append({"vao": vao, "bufs": [bp, bu, bi], "tex": tex, "size": max(x1 - x0, y1 - y0)})
        # 夜
        self.light_tex = self.textures.get(light_id) if nm else None
        self.light_b = tuple(nm.get("bounds", (0, 0, 1, 1))) if nm else (0, 0, 1, 1)
        self.light_g = (nm.get("ground_offset", 30), nm.get("ground_scale", 4)) if nm else (30, 4)
        self.no_win = list(nm.get("no_windows") or [])
        # 幅・形式の同じ 2 枚を縦につなぐ。GL 3.3 の 16 枠でも雨よけ用の深度を参照できる。
        (fw, self.feature_row), data = P.fac_tex
        (_, rows), features = P.feat_tex
        self.fac_tex = self.ctx.texture((fw, self.feature_row+rows), 4, data+features, dtype="f4")
        self.fac_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        if P.glow is not None or P.bridge_lamps is not None:
            glow = np.concatenate([a for a in (P.glow,P.bridge_lamps) if a is not None])
            b = ctx.buffer(glow.tobytes())
            vao = ctx.vertex_array(self.prog_glow, [(b, "3f 3f 2f", "aPos", "aCol", "aSB")])
            self.glow = {"vao": vao, "buf": b, "count": len(P.glow) if P.glow is not None else 0,
                         "all": len(glow)}
        for mk in nm.get("marks") or []:
            if mk.get("type") == "clock":
                self.clocks.append(self.make_clock(mk))
        self._build_cells()
        self.bank_src = getattr(P, "banks", None)     # 除雪の雪山（GPU へは、はじめて描くときに載せる）
        self.heightfields = P.heightfields
        self.coll = getattr(P, "coll", None)
        bmin, bmax = P.bmin, P.bmax
        cx, cz = (bmin[0] + bmax[0]) / 2, (bmin[2] + bmax[2]) / 2
        self.scene_center = np.array([cx, self.height_at(cx, -cz), cz])
        self.scene_radius = math.hypot(bmax[0] - bmin[0], bmax[2] - bmin[2]) / 2 + 40
        self.ground_extent = max([self.scene_radius, P.terrain_extent] + [g["size"] / 2 for g in self.grounds])
        self.shadow_dirty = True
        self.map = P
        self.home()

    def _reflection_uniforms(self, p, sun):
        """初めて必要になったときにだけ、画面外の反射用の区画表を GPU に送る。"""
        use = self.sapporo and self.shader >= 3
        self._set(p, "uSapporo", use)
        if not use:
            return
        self.atmosphere.bind(p)
        self.water.bind(p)
        trace = self.quality >= 1
        if trace and self.map.reflection is not None:
            grid, refs, faces, bounds = self.map.reflection
            self.map.reflection = None
            try:
                for a in (grid, refs, faces):
                    h, w, c = a.shape
                    t = self.ctx.texture((w, h), c, a, dtype="f4")
                    self.reflection_tex.append(t)
                    t.filter = (moderngl.NEAREST, moderngl.NEAREST)
                    t.repeat_x = t.repeat_y = False
                self.reflection_grid = bounds
            except (moderngl.Error, MemoryError):
                for t in self.reflection_tex:
                    t.release()
                self.reflection_tex = []
                self.reflection_grid = (0.0, 0.0, 0.0)
        self._set(p, "uCityGrid", self.reflection_grid if trace else (0.0, 0.0, 0.0))
        # 逆投影の平行移動は最後に行う。原点から遠い交差点でも反射の位置が揺れないようにする。
        self._set(p, "uViewRay", glmat(np.linalg.inv(self.cam["vp"][[0, 1, 3], :3])))
        self._set(p, "uCityAmb", tuple(map(float, sun["amb"])))
        self._set(p, "uCityCars", bool(self.layer_visible.get(9,True)))
        self._set(p, "uCityRow", self.feature_row)
        self._set(p, "uCityLayers", (int(self.layer_visible.get(1, True)), int(self.layer_visible.get(5, True)),
                                      int(self.windows_on), int(self.layer_visible.get("ground", True))))
        self._set(p, "uCitySnow", (self.wx["cover"], float(self.snow_opts["trees"]), float(self.snow_opts["roof"])))
        self._set(p, "uSeason", seasons.calendar(self))
        self._set(p, "uCityBounds", self.light_b)
        self._set(p, "uCityGround", self.light_g)
        rng = self.draw_range()
        self._set(p, "uCityRange", (*map(float, rng[0]), float(rng[1])) if rng else (0., 0., 0., 0.))
        self._set(p, "uCityLightVP", glmat(self.light_vp))
        self._set(p, "uCityBias", self.shadow_bias if self.shadows_on else -1.0)
        # sampler2DShadow と sampler2D は同じ単位に置けない。影の単位は常に _post で設定する。
        for slot, (name, t) in enumerate(zip(("uCells", "uRefs", "uFaces", "uCityFac", "uCityLight"),
                                              (self.reflection_tex or [self.no_light] * 3) +
                                              [self.fac_tex, self.light_tex or self.no_light]), 3):
            t.use(location=slot)
            self._set(p, name, slot)

    # ---------------------------------------------------------------- 地形・視点
    # ---------------------------------------------------------------- 描画距離
    def _build_cells(self):
        """すべてのメッシュの区画を 1 本の表にまとめる（毎コマの判定を 1 回の計算で済ませるため）"""
        first, count, mn, mx, mesh = [], [], [], [], []
        for i, m in enumerate(self.meshes):
            c = m["ray"].get("cells")
            m["celled"] = c is not None
            if c is None:
                continue
            first.append(c[0])
            count.append(c[1])
            mn.append(c[2])
            mx.append(c[3])
            mesh.append(np.full(len(c[0]), i, np.int32))
        self._draw_cache = None
        if not first:
            self.cells = None
            return
        mesh = np.concatenate(mesh)
        self.cells = {"first": np.concatenate(first).astype(np.int64), "count": np.concatenate(count).astype(np.int64),
                      "min": np.concatenate(mn).astype("f8"), "max": np.concatenate(mx).astype("f8"),
                      "mesh": mesh, "same": mesh[1:] == mesh[:-1]}
        self.cells["center"] = .5 * (self.cells["min"] + self.cells["max"])
        self.cells["extent"] = .5 * (self.cells["max"] - self.cells["min"])
        self.cells["radius"] = np.linalg.norm(self.cells["extent"], axis=1)

    def draw_range(self):
        """いま描く範囲 → (中心, 半径, 端をぼかす幅)。描画距離が無制限なら None。
        歩行中は自分の位置から測る。俯瞰では見ている場所から測り、カメラを引いた分だけ範囲も広げる
        （引いて全体を眺めたときに、地図が欠けてしまわないように）"""
        s = float(self.draw_dist)
        if s <= 0 or not self.map or self.cam is None:
            return None
        fade = max(s * 0.28, 60.0)
        if self.mode == "orbit":
            return np.array(self.orbit["target"], float), s + float(self.orbit["dist"]), fade
        return np.array(self.cam["eye"], float), s, fade

    def in_draw(self, enu, inner=0.0):
        """地図上の点（ENU）が、いま描いている範囲に入っているか（inner: 端からこの割合ぶん内側までを範囲とみなす）"""
        rng = self.draw_range()
        if rng is None:
            return True
        return math.dist((enu[0], enu[2], -enu[1]), rng[0]) <= rng[1] - rng[2] * inner

    def _draw_runs(self, rng, cam=None):
        """範囲・視野にかかる区画。隣り合う区画をまとめ、少し動いただけなら前の結果を使う。"""
        C = self.cells
        if C is None or (rng is None and cam is None):
            return None
        c, R = rng[:2] if rng is not None else (np.zeros(3), -1.)
        eye = planes = None
        move, turn = 12., .04
        if cam is not None:
            # 透視投影の左右と上下の面を、カメラを原点とする単位法線で表す。
            # 水中から見上げる反転視点のほうも自身の視野で独立に判定する。
            vp, eye = cam["vp"], np.asarray(cam["eye"], float)
            planes = np.vstack((vp[3, :3] + vp[:2, :3], vp[3, :3] - vp[:2, :3]))
            planes /= np.linalg.norm(planes, axis=1, keepdims=True)
        k = self._draw_cache
        if (k is not None and (R < .0) == (k[1] < .0) and (eye is None) == (k[2] is None)
                and np.linalg.norm(c - k[0]) + abs(R - k[1]) <= DRAW_SLACK
                and (eye is None or (np.linalg.norm(eye - k[2]) <= move
                                     and np.linalg.norm(planes - k[3], axis=1).max() <= turn))):
            return k[4]
        if rng is None:
            vis = np.ones(len(C["first"]), bool)
        else:
            d = np.maximum(np.maximum(C["min"] - c, c - C["max"]), 0.0)
            vis = np.einsum("ij,ij->i", d, d) <= (R + DRAW_SLACK) ** 2
        if eye is not None:
            idx = np.flatnonzero(vis)
            offset = C["center"][idx] - eye
            distance = np.sqrt(np.einsum("ij,ij->i", offset, offset))
            # 法線の変化による距離の誤差は、箱の最遠点までの距離 × 変化量以下。
            # 揺れる木・浮動小数の丸め分も外側に余裕をとる。
            pad = 1. + move + turn * (distance + C["radius"][idx])
            side = np.einsum("ij,kj->ik", offset, planes)
            side += np.einsum("ij,kj->ik", C["extent"][idx], np.abs(planes))
            vis[idx] = np.all(side >= -pad[:, None], axis=1)
        runs = self._runs(C, vis)
        self._draw_cache = (c.copy(), R, None if eye is None else eye.copy(), planes, runs)
        return runs

    @staticmethod
    def _runs(C, vis):
        start, end = vis.copy(), vis.copy()
        start[1:] &= ~(vis[:-1] & C["same"])
        end[:-1] &= ~(vis[1:] & C["same"])
        runs = {}
        first, count, mesh = C["first"], C["count"], C["mesh"]
        for a, b in zip(np.flatnonzero(start).tolist(), np.flatnonzero(end).tolist()):
            runs.setdefault(int(mesh[a]), []).append((int(first[a]), int(first[b] + count[b] - first[a])))
        return runs

    def height_at(self, x, y):
        hfs = getattr(self, "heightfields", None) or []
        for (x0, y0, x1, y1), h in hfs:
            if x < x0 or x > x1 or y < y0 or y > y1:
                continue
            ny, nx = h.shape
            fx = min((x - x0) / (x1 - x0) * (nx - 1), nx - 1.001)
            fy = min((y - y0) / (y1 - y0) * (ny - 1), ny - 1.001)
            c, r = int(fx), int(fy)
            tx, ty = fx - c, fy - r
            return float(h[r, c] * (1 - tx) * (1 - ty) + h[r, c + 1] * tx * (1 - ty)
                         + h[r + 1, c] * (1 - tx) * ty + h[r + 1, c + 1] * tx * ty)
        if not hfs:
            return 0.0
        x0, y0, x1, y1 = hfs[0][0]
        return self.height_at(min(max(x, x0), x1), min(max(y, y0), y1))

    def home(self):
        self.tracking = None
        self.lens = 1
        c = (self.map.meta.get("camera") if self.map else None) or {}
        t = c.get("target") or [0, 0, 0]
        self.orbit = {"target": [float(t[0]), float(t[2] if len(t) > 2 else 0), -float(t[1])],
                      "yaw": math.radians(c.get("yaw", -35)), "pitch": math.radians(c.get("pitch", 40)),
                      "dist": float(c.get("distance", 450))}
        self.mode = "orbit"

    def set_mode(self, mode):
        self.tracking = None
        self.lens = 1
        if mode == "walk" and self.mode != "walk":
            t = self.orbit["target"]
            self.walk = {"pos": [t[0], 1.6, t[2]], "yaw": self.orbit["yaw"], "pitch": 0.05}
            self.jump_h, self.jump_v = 0.0, 0.0
        elif mode == "orbit" and self.mode == "walk":
            w = self.walk
            f = (-math.sin(w["yaw"]), -math.cos(w["yaw"]))
            self.orbit.update(target=[w["pos"][0] + f[0] * 60, 0.0, w["pos"][2] + f[1] * 60],
                              yaw=w["yaw"], pitch=0.5, dist=160.0, level=None, sight=False)
        self.mode = mode

    def fly_to(self, enu, dist=140.0):
        self.set_mode("orbit")
        self.orbit["level"] = None
        self.orbit["sight"] = False
        self.orbit["target"] = [enu[0], 0.0, -enu[1]]
        self.orbit["dist"] = dist
        self.orbit["pitch"] = max(self.orbit["pitch"], 0.45)

    @property
    def magnification(self):
        return self.lens if self.sapporo and self.shader >= 3 else 1

    def track(self, key):
        """時刻の変化に合わせて天体の方に向く。解除後も視線はそのまま。"""
        self.tracking = key if self.sapporo and self.shader >= 3 and key in star_guide.TARGETS else None
        self._last_aim = None
        if self.tracking and self.mode == "orbit":
            self._track_eye = self.camera()["eye"].copy()

    def _aim(self):
        if self._last_aim == (self.tracking, self._sky_key):
            return
        key = self.tracking
        self._last_aim = key, self._sky_key
        direction = star_guide.sightline(key, *self._sky_key)
        if direction[1] < .0 or (key not in ("sun","moon") and not celestial.is_night(*self._sky_key)):
            self.tracking = None
            return
        yaw = math.atan2(-direction[0], -direction[2])
        pitch = min(1.5706, math.asin(min(1., direction[1])))
        if self.mode == "walk":
            self.walk.update(yaw=yaw, pitch=pitch)
        else:
            # 回転中心を空中に移す。追尾時に視点が地上に引き戻されないようにする。
            dist = min(self.orbit["dist"], 48.)
            center = self._track_eye + dist*direction
            self.orbit.update(yaw=yaw, pitch=-pitch, dist=dist, level=float(center[1]),
                              target=center.tolist(), sight=True)

    def camera(self, pixel_offset=None):
        w, h = self.size
        aspect = w / max(h, 1)
        o, wk = self.orbit, self.walk
        ground = self.height_at(o["target"][0], -o["target"][2])
        o["target"][1] = (o["level"] if o.get("sight") else
                          ground if o.get("level") is None else max(ground, o["level"]))
        wk["pos"][1] = self.height_at(wk["pos"][0], -wk["pos"][2]) + 1.6 + self.jump_h - self.step_lag
        if self.mode == "orbit":
            if o.get("level") is not None and not (o.get("sight") and self.tracking):
                o["pitch"] = max(o["pitch"],self._orbit_floor())
            back = np.array([math.sin(o["yaw"]) * math.cos(o["pitch"]), math.sin(o["pitch"]),
                             math.cos(o["yaw"]) * math.cos(o["pitch"])])
            eye = np.array(o["target"]) + back * o["dist"]
            center, fov, near = np.array(o["target"]), 50.0, max(0.5, o["dist"] * 0.01)
        else:
            look = np.array([-math.sin(wk["yaw"]) * math.cos(wk["pitch"]), math.sin(wk["pitch"]),
                             -math.cos(wk["yaw"]) * math.cos(wk["pitch"])])
            eye = np.array(wk["pos"], float)
            center, fov, near = eye + look, 72.0, 0.15
        far = max(6000.0, getattr(self, "ground_extent", 1000) * 4)
        # 望遠では視点を動かさず焦点距離だけを変える。水鏡や選択判定も同じ投影を使う。
        th = math.tan(math.radians(fov) / 2) / self.magnification
        self.fov = 2. * math.atan(th)
        vp = perspective(self.fov, aspect, near, far) @ look_at(eye, center, [0, 1, 0])
        if pixel_offset is not None:
            # 静止画の標本ごとに投影中心を 1 画素未満ずらす。視点や焦点距離は変えない。
            vp[:2] += vp[3] * (2.*np.asarray(pixel_offset)/[w,h])[:,None]
        self.cam = {"eye": eye, "vp": vp, "inv": np.linalg.inv(vp), "near": near, "far": far, "tan": (th * aspect, th)}
        return self.cam

    def sun_day(self):
        t = (self.hour - 6) / 12
        el = max(math.sin(math.pi * t), 0.02) * math.radians(72)
        az = math.radians(90 + 180 * t)
        e, n, u = math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)
        warm = 1 - min(u * 2.2, 1)
        return {"dir": norm([e, u, -n]),
                "col": np.array([0.95, (0.93 - warm * 0.25) * 0.95, (0.85 - warm * 0.45) * 0.95]),
                "amb": np.array([0.42 + warm * 0.05, 0.45 - warm * 0.03, 0.52 - warm * 0.1]),
                "zenith": np.array([0.22 - warm * 0.08, 0.45 - warm * 0.15, 0.80 - warm * 0.2]),
                "horizon": np.array([0.72 + warm * 0.2, 0.80 - warm * 0.05, 0.88 - warm * 0.25])}

    def set_sky(self, day, hour, animate=False):
        """空と時計の時刻を設定。手動の時刻指定と早送りは昼夜をまたいでも即座に追従。"""
        self.sky_date = day
        self.night = celestial.is_night(day,hour)
        if self.night:
            self.night_hour = hour
        else:
            self.hour = hour
        if not animate:
            self._sky_switch = self.night
            self._sky_transition = None

    def _update_sky_time(self, dt):
        """時刻の変更は直ちに反映。夜モードを切り替えたときだけ夕方や朝を経由する。"""
        hour = self.night_hour if self.night else self.hour
        if dt <= .0 or self._sky_hour is None:
            self._sky_transition = None
        elif self._sky_switch != self.night:
            self._sky_transition = (self._sky_hour, hour, .0)
        self._sky_switch = self.night
        if self._sky_transition is not None:
            start, end, t = self._sky_transition
            t += dt / 1.45
            if t >= 1. or end != hour:
                self._sky_transition = None
            else:
                self._sky_transition = (start, end, t)
                hour = start + (end-start)*t*t*(3.-2.*t)
        key = self.sky_date, hour
        if key != self._sky_key:
            self.shadow_dirty = True
        self._sky_hour, self._sky_key = hour, key

    def sun(self):
        if self.sapporo and self.shader >= 3:
            sky = celestial.lighting(self.sky_date, self._sky_hour if self._sky_hour is not None else
                                     (self.night_hour if self.night else self.hour), self.natural_disks)
            self.night_t = sky["night"]
            return self._weather_light(sky)
        day = self.sun_day()
        k = self.night_t
        if k <= 0:
            return self._weather_light(day)
        el, az = math.radians(38), math.radians(205)
        moon = {"dir": norm([math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)]),
                "col": np.array([0.55, 0.6, 0.75]), "amb": np.array([0.05, 0.06, 0.1]),
                "zenith": np.array([0.01, 0.015, 0.045]), "horizon": np.array([0.09, 0.085, 0.11])}
        out = {key: day[key] + (moon[key] - day[key]) * k for key in ("col", "amb", "zenith", "horizon")}
        out["dir"] = moon["dir"] if k > 0.5 else day["dir"]
        return self._weather_light(out)

    # ---------------------------------------------------------------- 天気
    def weather_goal(self):
        """選んだ天気のときの空模様（行き着く先）"""
        w = self.weather
        after = self.sapporo and self.shader >= 3 and self.sky_effect == "rainbow" and w == "clear"
        return {"oc": {"rain": 1.0, "snow": 0.92}.get(w, 0.0), "wet": 1.0 if w == "rain" else .78 if after else 0.0,
                "rain": 1.0 if w == "rain" else 0.0, "fall": 1.0 if w == "snow" else 0.0,
                "cover": 1.0 if self.snow_cover else 0.0}

    def step_weather(self, dt):
        for k, goal in self.weather_goal().items():
            v = self.wx[k]
            if v != goal:
                up, down = WX_RATE[k]
                self.wx[k] = min(goal, v + up * dt) if goal > v else max(goal, v - down * dt)

    def snap_weather(self):
        """移り変わりを待たずに、選んだ天気にする"""
        self.wx.update(self.weather_goal())

    def snowiness(self):
        """降っているものが雨か雪か（0 = 雨, 1 = 雪）"""
        tot = self.wx["rain"] + self.wx["fall"]
        return self.wx["fall"] / tot if tot > 1e-6 else (1.0 if self.weather == "snow" else 0.0)

    def weather_grade(self):
        """曇りの日の全体の明るさ（雨の日は暗く、雪の日は空が白いのであまり暗くならない）"""
        return 1.0 - 0.10 * self.wx["oc"] * (1.0 - 0.8 * self.snowiness())

    def _weather_light(self, s):
        """天気に合わせた日ざし・空の色。曇ると日ざしが弱まり、空は灰色（雪の日は白っぽく、夜は街明かりで赤みがかる）"""
        oc, cov = self.wx["oc"], self.wx["cover"]
        if oc <= 0 and cov <= 0:
            return s
        k, sn = float(self.night_t), self.snowiness()

        def mix(a, b, t):
            a, b = np.asarray(a, float), np.asarray(b, float)
            return a + (b - a) * t
        lum = 0.5 + 0.5 * min(max(float(s["dir"][1]), 0.0) * 2.2, 1.0)      # 朝夕は雲も暗い
        zen = mix(mix([0.42, 0.45, 0.50], [0.72, 0.74, 0.78], sn) * lum, mix([0.030, 0.030, 0.036], [0.085, 0.066, 0.062], sn), k)
        hor = mix(mix([0.62, 0.65, 0.69], [0.85, 0.86, 0.89], sn) * lum, mix([0.085, 0.080, 0.085], [0.17, 0.13, 0.115], sn), k)
        out = dict(s)
        out["zenith"], out["horizon"] = mix(s["zenith"], zen, oc), mix(s["horizon"], hor, oc)
        out["col"] = np.asarray(s["col"], float) * (1.0 - 0.5 * oc)
        amb = np.asarray(s["amb"], float)
        amb = mix(amb, np.full(3, amb.mean()), 0.8 * oc) * (1.0 + (0.42 - 0.14 * sn) * oc)     # 雲全体が光るので、日かげは明るい
        out["amb"] = amb * (1.0 + 0.22 * cov)                              # 雪の照り返しで、日かげも明るい
        return out

    # ---------------------------------------------------------------- 入力
    def _orbit_floor(self):
        o = self.orbit
        if o.get("level") is None:
            return .05
        if o.get("sight"):
            back = o["dist"]*math.cos(o["pitch"])
            x = o["target"][0]+math.sin(o["yaw"])*back
            z = o["target"][2]+math.cos(o["yaw"])*back
            slope = (self.height_at(x,-z)+1.5-o["level"])/max(1.,o["dist"])
            return math.asin(max(-.99999999, min(.99999999, slope)))
        height = o["level"]-self.height_at(o["target"][0],-o["target"][2])
        return max(-.4,min(.05,(1.6-height)/max(1.,o["dist"])))

    def rotate(self, dx, dy):
        self.tracking = None
        dx, dy = dx / self.magnification, dy / self.magnification
        if self.mode == "orbit":
            self.orbit["yaw"] -= dx * 0.005
            self.orbit["pitch"] = min(max(self.orbit["pitch"] + dy * 0.005, self._orbit_floor()), 1.55)
        else:
            self.walk["yaw"] += dx * 0.004
            self.walk["pitch"] = min(max(self.walk["pitch"] + dy * 0.004, -1.45), 1.5706 if self.sapporo else 1.45)

    def look(self, dx, dy, sens=0.0022):
        """歩行中のマウス視点（マウスを右へ動かすと右を、上へ動かすと上を向く）"""
        if self.mode != "walk":
            return
        self.tracking = None
        sens /= self.magnification
        self.walk["yaw"] -= dx * sens
        self.walk["pitch"] = min(max(self.walk["pitch"] - dy * sens, -1.45), 1.5706 if self.sapporo else 1.45)

    def pan(self, dx, dy):
        if self.mode != "orbit":
            return
        self.tracking = None
        o = self.orbit
        s = o["dist"] * 0.0016 / self.magnification
        rt = (math.cos(o["yaw"]), -math.sin(o["yaw"]))
        fw = (-math.sin(o["yaw"]), -math.cos(o["yaw"]))
        o["target"][0] += (-rt[0] * dx + fw[0] * dy) * s
        o["target"][2] += (-rt[1] * dx + fw[1] * dy) * s

    def zoom(self, delta):
        if self.mode == "orbit":
            self.tracking = None
            self.orbit["dist"] = min(max(self.orbit["dist"] * math.exp(delta * 0.0012), 15),
                                     getattr(self, "ground_extent", 1000) * 2.5)
        else:
            y, d = self.walk["yaw"], -delta * 0.02
            self._walk_move(-math.sin(y) * d, -math.cos(y) * d)

    GRAVITY = 9.8
    step_lag = 0.0            # 段を上がった直後の、視点の遅れ（m）。少しずつ 0 に戻して、がたつきをならす

    def _coll(self):
        """いま使う当たり判定（切ってあるとき・歩行でないときは None）。雪山と水面の状態も合わせる"""
        c = self.coll if (self.collide_on and self.mode == "walk") else None
        if c is not None:
            k = float(self.wx["cover"])
            on = k > 0.01 and self.snow_opts["banks"] and self.bank_src is not None
            c.bank_scale = BANK_SCALE[int(self.snow_opts["amount"])] * k * k * (3 - 2 * k) if on else 0.0
            c.water_block = not (k > 0.5 and self.snow_opts["ice"])       # 凍った水面は歩ける
        return c

    def _walk_move(self, dx, dz):
        """歩行の水平移動。当たり判定があれば、壁にめり込まないように少しずつ進む"""
        w = self.walk["pos"]
        c = self._coll()
        if c is None:
            w[0] += dx
            w[2] += dz
            return
        n = min(max(1, int(math.ceil(math.hypot(dx, dz) / 0.1))), 40)
        for _ in range(n):
            feet = self.height_at(w[0], -w[2]) + self.jump_h
            w[0], w[2] = c.move(w[0], w[2], w[0] + dx / n, w[2] + dz / n, feet, self.jump_h > 0.05)

    def update_walk(self, dt):
        if self.mode != "walk":
            return
        k = self.keys
        w = self.walk["pos"]
        c = self._coll()
        # 足元の床（車の屋根・ベンチ・橋など）。地面からの高さ
        fl = 0.0
        if c is not None:
            g = self.height_at(w[0], -w[2])
            top = c.floor(w[0], w[2], g + self.jump_h + collide.STEP)
            if top is not None:
                fl = max(0.0, top - g)
        # ジャンプ: 地面や床にいるときに Space で跳ぶ（走っているときは少し高く）。押し続けると着地のたびに跳ぶ
        self.step_lag *= math.exp(-min(dt, 0.1) * 14.0)
        if self.jump_v <= 0.0 and self.jump_h <= fl + 1e-3:
            if fl - self.jump_h > 0.02:
                self.step_lag = min(self.step_lag + fl - self.jump_h, 0.4)
            self.jump_h = fl                                  # 低い段はそのまま上がる
            if "Space" in k:
                self.jump_v = 5.6 if "Shift" in k else 4.7       # 高さ 約 1.6 m / 1.1 m
        if self.jump_h > fl or self.jump_v > 0.0:
            t = min(dt, 0.05)
            self.jump_h += self.jump_v * t - 0.5 * self.GRAVITY * t * t
            self.jump_v -= self.GRAVITY * t
            if self.jump_h <= fl and self.jump_v <= 0.0:
                self.jump_h, self.jump_v = fl, 0.0
        f = (("W" in k or "Up" in k) - ("S" in k or "Down" in k))
        s = (("D" in k or "Right" in k) - ("A" in k or "Left" in k))
        if not f and not s:
            return
        speed = (16 if "Shift" in k else 5) * min(dt, 0.1)        # 描画が一瞬止まっても、1 コマで進みすぎない（壁を飛び越えないように）
        y = self.walk["yaw"]
        fw, rt = (-math.sin(y), -math.cos(y)), (math.cos(y), -math.sin(y))
        ln = math.hypot(f, s)
        self._walk_move((fw[0] * f + rt[0] * s) / ln * speed, (fw[1] * f + rt[1] * s) / ln * speed)

    def project(self, enu):
        """ENU → (画面 x, y [px], w)。w <= 0 はカメラの後ろ"""
        p = self.cam["vp"] @ np.array([enu[0], enu[2], -enu[1], 1.0])
        if p[3] <= 1e-6:
            return None
        w, h = self.size
        return ((p[0] / p[3] * 0.5 + 0.5) * w, (0.5 - p[1] / p[3] * 0.5) * h, p[3])

    def raycast(self, px, py):
        """画面座標 → {t, point(ENU), fid} または None"""
        if not self.cam or not self.map:
            return None
        w, h = self.size
        nx, ny = px / w * 2 - 1, 1 - py / h * 2
        a = self.cam["inv"] @ np.array([nx, ny, -1, 1.0])
        b = self.cam["inv"] @ np.array([nx, ny, 1, 1.0])
        o = a[:3] / a[3]
        d = norm(b[:3] / b[3] - o)
        inv = 1 / np.where(np.abs(d) < 1e-12, 1e-12, d)
        best, hit = np.inf, 0

        def box(mn, mx, tmax):
            ta, tb = (mn - o) * inv, (mx - o) * inv
            t0, t1 = max(np.minimum(ta, tb).max(), 0), min(np.maximum(ta, tb).min(), tmax)
            return t0 <= t1

        for m in self.meshes:
            L = m["layer"]
            if m["name"] == bridges.NAME and self.shader < 3:
                continue
            if not self.layer_visible.get(L, True) or (L == 7 and not self.layer_visible["ground"]):
                continue
            r = m["ray"]
            if not r["chunks"] or not box(r["bmin"], r["bmax"], best):
                continue
            P = r["pos"]
            tri = r["idx"].reshape(-1, 3)
            for s, e, mn, mx in r["chunks"]:
                if not box(mn, mx, best):
                    continue
                T = tri[s:e]
                v0, v1, v2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
                e1, e2 = v1 - v0, v2 - v0
                pv = np.cross(d, e2)
                det = (e1 * pv).sum(1)
                ok = np.abs(det) > 1e-9
                idet = np.where(ok, 1 / np.where(ok, det, 1), 0)
                tv = o - v0
                u = (tv * pv).sum(1) * idet
                qv = np.cross(tv, e1)
                v = (qv @ d) * idet
                t = (e2 * qv).sum(1) * idet
                good = ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < best)
                if good.any():
                    i = int(np.argmin(np.where(good, t, np.inf)))
                    best = float(t[i])
                    fu = r["feat_u"]
                    hit = int(fu[T[i, 0]]) if fu is not None else 0
        if not np.isfinite(best):
            return None
        g = o + d * best
        rng = self.draw_range()
        if rng is not None and float(np.linalg.norm(g - rng[0])) > rng[1]:      # 描画距離の外（描いていない）
            return None
        return {"t": best, "point": [float(g[0]), float(-g[2]), float(g[1])], "fid": hit}

    def pin_scale(self, enu):
        if not self.cam:
            return 6.0
        e = self.cam["eye"]
        dist = math.hypot(enu[0] - e[0], enu[2] - e[1], -enu[1] - e[2])
        return min(max(dist * 0.05, 3), 60)

    def enu_to_latlon(self, x, y):
        lat0, lon0 = self.map.origin[0], self.map.origin[1]
        R = 6378137
        return (lat0 + y / (R * math.pi / 180), lon0 + x / (math.cos(math.radians(lat0)) * R * math.pi / 180))

    # ---------------------------------------------------------------- 時計・ピンの形
    def make_clock(self, mk):
        ctx = self.ctx
        cx, cy, cz = mk["center"]
        nx, ny = mk["normal"]
        w, h = mk["width"] / 2, mk["height"] / 2
        rx, ry = -ny, nx
        P = [(cx - rx * w, cy - ry * w, cz - h), (cx + rx * w, cy + ry * w, cz - h),
             (cx + rx * w, cy + ry * w, cz + h), (cx - rx * w, cy - ry * w, cz + h)]
        pos = np.array([(p[0], p[2], -p[1]) for p in P], "f4")
        nor = np.array([(nx, 0, -ny)] * 4, "f4")
        uv = np.array([0, 1, 1, 1, 1, 0, 0, 0], "f4")
        bufs = [ctx.buffer(pos.tobytes()), ctx.buffer(nor.tobytes()), ctx.buffer(uv.tobytes()),
                ctx.buffer(np.array([0, 1, 2, 0, 2, 3], "u4").tobytes())]
        vao = ctx.vertex_array(self.prog_main, [(bufs[0], "3f", "aPos"), (bufs[1], "3f", "aNor"), (bufs[2], "2f", "aUv")],
                               index_buffer=bufs[3], index_element_size=4)
        W, H = 512, max(16, round(512 * mk["height"] / mk["width"]))
        tex = ctx.texture((W, H), 3, alignment=1)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        return {"vao": vao, "bufs": bufs, "tex": tex, "size": (W, H), "shown": "", "style": mk.get("style")}

    def update_clock(self, c):
        if self.sapporo and self.shader >= 3 and self.clock_follows_sky and self._sky_hour is not None:
            h,m = divmod(round(self._sky_hour*60)%1440,60)
            txt = f"{h:02d}:{m:02d}"
        else:
            txt = time.strftime("%H:%M")
        if c["shown"] == txt or not self.make_clock_texture:
            return
        c["shown"] = txt
        if c.get("style"):
            c["tex"].write(self.make_clock_texture(txt, *c["size"], c["style"]))
        else:
            c["tex"].write(self.make_clock_texture(txt, *c["size"]))

    def build_pin_geometry(self):
        pos, nor, idx = [], [], []

        def add(p, n):
            pos.append(p)
            nor.append(n)
            return len(pos) - 1
        r = 0.035
        for k in range(6):
            a1, a2 = k * math.pi / 3, (k + 1) * math.pi / 3
            am = (a1 + a2) / 2
            n = (math.cos(am), 0, math.sin(am))
            v = [add(p, n) for p in ((r * math.cos(a1), 0, r * math.sin(a1)), (r * math.cos(a2), 0, r * math.sin(a2)),
                                     (r * math.cos(a2), 0.72, r * math.sin(a2)), (r * math.cos(a1), 0.72, r * math.sin(a1)))]
            idx += [v[0], v[1], v[2], v[0], v[2], v[3]]
        R, cy, S, T = 0.16, 0.84, 12, 8
        base = len(pos)
        for i in range(T + 1):
            for j in range(S + 1):
                th, ph = i / T * math.pi, j / S * math.pi * 2
                n = (math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph))
                add((n[0] * R, cy + n[1] * R, n[2] * R), n)
        for i in range(T):
            for j in range(S):
                a = base + i * (S + 1) + j
                b = a + S + 1
                idx += [a, b, a + 1, a + 1, b, b + 1]
        ctx = self.ctx
        bp, bn = ctx.buffer(np.array(pos, "f4").tobytes()), ctx.buffer(np.array(nor, "f4").tobytes())
        bi = ctx.buffer(np.array(idx, "u4").tobytes())
        self.pin_vao = ctx.vertex_array(self.prog_main, [(bp, "3f", "aPos"), (bn, "3f", "aNor")],
                                        index_buffer=bi, index_element_size=4)

    # ---------------------------------------------------------------- 描画
    def shadow_focus(self):
        """影を計算する範囲（中心, 半径）。近くを見ているときは狭くして細かい影にする"""
        if self.mode == "walk":
            w = self.walk
            c = np.array([w["pos"][0] - math.sin(w["yaw"]) * 60, w["pos"][1], w["pos"][2] - math.cos(w["yaw"]) * 60])
            R = 240.0
        else:
            c = np.array(self.orbit["target"], float)
            R = max(self.orbit["dist"] * 1.2, 150.0)
        if R >= self.scene_radius * 0.8:
            return np.array(self.scene_center, float), float(self.scene_radius)
        return c, float(R)

    def render_shadow(self, sun):
        c, R = self.shadow_focus()
        self.shadow_c, self.shadow_R = c, R
        # 光の来る側は、範囲の外の高い建物の影も落ちるよう十分手前から写す
        back = min(max(R * 2, 900.0, 260.0 / max(float(sun["dir"][1]), 0.05)), self.scene_radius * 4)
        eye = c + sun["dir"] * back
        far = back + R + 300.0
        up = [0, 0, 1] if abs(sun["dir"][1]) > 0.99 else [0, 1, 0]
        self.light_vp = ortho(-R, R, -R, R, 1, far) @ look_at(eye, c, up)
        self.shadow_bias = max(0.25, 2 * R / self.shadow_size * 2.0) / far
        detail = self.sapporo and self.shader >= 3
        if detail:
            self.light_vp = shadow_detail.snapped(self.light_vp, self.shadow_size)
            self.shadow_bias = max(.038, 2*R/self.shadow_size*1.13) / far
        winter = detail and self._winter_shadow and self.map.trees is not None
        self._draw_shadow(self.light_vp, self.shadow_fbo, 2 if winter else 0, detail)
        self.shadow_dirty = False

    def _draw_shadow(self, vp, fbo, tree_mode, cull, roof=False):
        ctx = self.ctx
        fbo.use()
        fbo.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        ctx.polygon_offset = (1.24, 2.) if cull else (1.5, 3.)
        self._set(self.prog_depth, "uLightVP", glmat(vp))
        runs = None
        if cull and self.cells is not None:
            runs = self._runs(self.cells,shadow_detail.visible_cells(self.cells,vp))
        for i,m in enumerate(self.meshes):
            L = m["layer"]
            if m["name"] == bridges.NAME and self.shader < 3:
                continue
            if not self.layer_visible.get(L, True) or L in (2, 3, 8, 12):
                continue
            if (not roof and L == 7) or (roof and L == 5):
                continue
            self._set(self.prog_depth,"uTreeDepth",tree_mode if L == 5 else 0)
            close_cars = cull and self.fleet and self.fleet.active and m["ray"].get("fleet")
            if close_cars:
                self.fleet.begin(self.prog_depth)
            if runs is not None and m["celled"]:
                for first, count in runs.get(i,()):
                    m["dvao"].render(moderngl.TRIANGLES,vertices=count,first=first)
            else:
                m["dvao"].render(moderngl.TRIANGLES)
            if close_cars:
                self.fleet.finish(self.prog_depth,depth=True)
        ctx.polygon_offset = (0.0, 0.0)

    def _near_shadows(self, cam, sun, tick, force):
        c,R,fade = shadow_detail.Detail.focus(self,cam)
        if self.detail_shadow and self.detail_shadow.level != self.quality:
            self.detail_shadow.release()
            self.detail_shadow = None
        if self.detail_shadow is None:
            if fade <= 0.:
                return
            self.detail_shadow = shadow_detail.Detail(self.ctx,self.quality)
        near = self.detail_shadow
        force = force or near.fade <= .0 or near.changed(c,R)
        near.fade = fade
        if near.fade <= .0:
            return
        if force:
            near.center, near.radius = c, R
            ray = sun["dir"]
            back = min(max(700.,260./max(ray[1],.05)),self.scene_radius*4.)
            far = back + 280. + R
            up = [0,0,1] if abs(ray[1]) > .99 else [0,1,0]
            vp = ortho(-R,R,-R,R,1.,far) @ look_at(c+ray*back,c,up)
            near.vp = shadow_detail.snapped(vp,near.size)
            near.span = far - 1.
            self._draw_shadow(near.vp, near.static, 1 if self.foliage else 0, True)
        near.animate(self,cam["eye"],tick,force)

    def _scene(self, cam, sun, night_t, shadows, fog, sel=0.0, rng=None, wx=None):
        """地図の本体（地面・建物・道路など）を、いま使っている描画先に描く"""
        ctx = self.ctx
        p = self.prog_main
        S = lambda k, v: self._set(p, k, v)  # noqa: E731
        S("uVP", glmat(cam["vp"]))
        S("uLightVP", glmat(self.light_vp))
        high = bool(self.sapporo and wx and self.shader >= 3)
        S("uNormalBias", max(.035,float(self.shadow_R)*1.6/self.shadow_size) if high else .35)
        shadow_detail.bind(self.detail_shadow,p,high and shadows)
        night_lights.bind(self, p, high)
        S("uModel", glmat(np.eye(4)))
        S("uTint", (0.0, 0.0, 0.0, 0.0))
        S("uColDef", (0.8, 0.8, 0.8, 1.0))
        for k in ("dir", "col", "amb"):
            S({"dir": "uSunDir", "col": "uSunCol", "amb": "uAmb"}[k], tuple(map(float, sun[k])))
        S("uNight", float(night_t))
        S("uStyled", getattr(self, "styled", 0.0))
        S("uGroundModel", getattr(self, "ground_model", 0.0))
        S("uGridRot", getattr(self, "grid_rot", 0.0))
        (self.textures.get(getattr(self, "mat_id", None)) or self.no_light).use(location=4)
        S("uMatMap", 4)
        S("uMatB", getattr(self, "mat_b", (0.0, 0.0, 1.0, 1.0)))
        flow_t = self.textures.get(getattr(self, "flow_id", None))
        (flow_t or self.no_light).use(location=9)
        S("uFlowMap", 9)
        S("uHasFlow", 1.0 if flow_t is not None else 0.0)
        shore = self.textures.get(self.shore_id)
        S("uShore", 7)
        S("uHasShore", bool(shore is not None))
        (shore or self.no_light).use(location=7)
        nw = (self.no_win + [-9, -9, -9, -9])[:4]
        S("uNoWin", tuple(float(x) for x in nw))
        (self.light_tex or self.no_light).use(location=2)
        S("uLightMap", 2)
        precipitation.bind(self,p,high)
        self.fac_tex.use(location=5)
        S("uFacTex", 5)
        S("uFeatureRow", self.feature_row)
        S("uFacade", 0.0)
        tick = float(wx["time"]) if wx else self.tick
        S("uTime", tick)
        S("uSway", float(self.sway) * (1.0 + 0.8 * float((wx or {}).get("rain", 0.0))))      # 木の揺れ（雨の日は風が強い）
        S("uLightB", tuple(map(float, self.light_b)))
        S("uGround", tuple(map(float, self.light_g)))
        S("uHorizon", tuple(map(float, sun["horizon"])))
        S("uCam", tuple(map(float, cam["eye"])))
        S("uShadowOn", bool(shadows))
        S("uWindows", bool(self.windows_on))
        S("uSel", float(sel))
        S("uFog", float(fog))
        S("uShadowBias", float(self.shadow_bias))
        S("uPcf", int(self.q["pcf"]))
        S("uDetail", float(self.q["detail"]))
        S("uZenith", tuple(map(float, sun["zenith"])))
        S("uDrawC", tuple(map(float, rng[0])) if rng else (0.0, 0.0, 0.0))      # 描画距離: 範囲の外は描かない
        S("uDraw", float(rng[1]) if rng else 0.0)
        S("uDrawW", float(rng[2]) if rng else 1.0)
        S("uOvercast", float(wx["oc"]) if wx else 0.0)                       # 天気（ミニマップはいつも晴れ・雪なし）
        S("uWet", float(wx["wet"]) if wx else 0.0)
        S("uRain", float(wx["rain"]) if wx else 0.0)
        S("uFall", float(wx["fall"]) if wx else 0.0)
        S("uSnow", float(wx["cover"]) if wx else 0.0)
        S("uSeason", seasons.calendar(self) if high else (0.,0.,0.,0.))
        S("uGrade", float(wx["grade"]) if wx else 1.0)
        S("uSSR", 1.0 if (wx and wx["ssr"]) else 0.0)
        S("uShade", int(self.shader) if wx else min(int(self.shader), 2))    # ミニマップは「標準」まで
        S("uSapporo", high)
        S("uTownFade", (2 if self.atmosphere.detail else 1) if high and self.atmosphere.backdrop > .0 else 0)
        S("uPlaneClip", tuple(wx["clip"]) if wx and "clip" in wx else (.0,.0,.0,.0))
        S("uBasinCount", 0)
        S("uFootingCount", 0)
        S("uWaves", 6)
        contact = self.fleet.contacts if high and self.fleet and self.layer_visible.get(9,True) else 0
        S("uUnderCount", contact)
        if contact:
            p["uUnderCar"].write(self.fleet.occluders)
        trees = .0
        if high:
            self.atmosphere.bind(p)
            if self.layer_visible.get(5, True) and self.foliage:
                trees = self.foliage.distance(self.quality)
            self.water.waves.use(location=6)
            plane = self.water.plane
            S("uWaterLevel", tuple(plane) if plane is not None else (.0,.0,.0,.0))
            S("uHeightScale", self.water.height_scale)
            S("uWaveGain", self.wave_scale)
            if self.map.footings is not None and self.layer_visible.get(6,True):
                self.water.footings(p,cam["eye"],self.map.footings)
            if self.fountains and self.layer_visible[4]:
                self.fountains.set_basins(p, cam, rng)
        S("uTreeRange", trees)
        so = self.snow_opts
        S("uSnowOpt", (SNOW_AMOUNT[int(so["amount"])], float(so["road"]), 1.0 if so["walk"] else 0.0, 0.0))
        S("uSnowOpt2", (1.0 if so["roof"] else 0.0, 1.0 if so["trees"] else 0.0, 1.0 if so["ice"] else 0.0, 0.0))
        S("uBank", (0.0, 0.0, 1.0, 0.0))
        runs = self._draw_runs(rng, cam if high else None)
        S("uLayer", 0)
        S("uHasSurf", (0.0, 0.0))
        self.shadow_tex.use(location=1)
        S("uShadow", 1)
        S("uTex", 0)
        # 地表（v1.0 形式）
        if self.layer_visible["ground"] and self.grounds:
            S("uMode", 1)
            S("uHas", (0.0, 0.0, 1.0, 0.0))
            S("uColDef", (1.0, 1.0, 1.0, 1.0))
            for g in self.grounds:
                g["tex"].use(location=0)
                g["vao"].render(moderngl.TRIANGLES)
            S("uColDef", (0.8, 0.8, 0.8, 1.0))
        for i, m in enumerate(self.meshes):
            L = m["layer"]
            if m["name"] == bridges.NAME and not high:
                continue
            if not self.layer_visible.get(L, True):
                continue
            if L == 7 and not self.layer_visible["ground"]:
                continue
            part = runs.get(i) if (runs is not None and m["celled"]) else None
            if runs is not None and m["celled"] and not part:
                continue                                   # 描画距離の外
            if m["name"] == "ライトアップ" and night_t < 0.05:
                continue
            overlay = L in OVERLAY
            if overlay:
                ctx.polygon_offset = (-1.0, -4.0 if L in (2, 12) else -8.0)
            S("uHas", m["has"])
            S("uHasSurf", m.get("surf", (0.0, 0.0)))
            S("uLayer", int(L))
            S("uProp", PROP_FINISH.get(m["name"],0))
            S("uMode", (1 if L == 7 else 3 if L == 10 else 4 if L == 12 else 2) if m["tex"] else 0)
            S("uFacade", 1.0 if (L == 1 and not m["tex"] and m["has"][2] > 0.5) else 0.0)
            if m["tex"]:
                m["tex"].use(location=0)
            close_cars = high and self.fleet and self.fleet.active and m["ray"].get("fleet")
            if close_cars:
                self.fleet.begin(p)
            waves = m.get("waves") if high and self.quality>0 and "clip" not in wx else None
            if waves is not None:
                part = waves.begin(self, cam["eye"], part, len(m["ray"]["idx"]), water._split_triangle)
            if part is None:
                m["vao"].render(moderngl.TRIANGLES)
            else:
                for f0, n in part:
                    m["vao"].render(moderngl.TRIANGLES, vertices=n, first=f0)
            if close_cars:
                self.fleet.finish(p)
            if waves is not None:
                waves.draw(p)
            if overlay:
                ctx.polygon_offset = (0.0, 0.0)
        S("uHasSurf", (0.0, 0.0))
        S("uProp", 0)
        if wx and wx["cover"] > 0.01 and self.snow_opts["banks"] and self.bank_src is not None:
            self._draw_banks(wx, rng)
        if trees > 0.:
            self.foliage.render(self, cam, sun, fog, wx, rng, tick, trees, shadows)
        if high and self.meadow and self.quality > 0:
            self.meadow.render(self,cam,sun,wx,tick,shadows)
        if self.detail_shadow is not None:
            self.detail_shadow.raw.clear(location=14)
        S("uLayer", 0)

    def _draw_banks(self, wx, rng):
        """除雪した雪の山を描く（カメラの近くだけ。積もり始めは低く、だんだん高くなる）"""
        ctx, src = self.ctx, self.bank_src
        if self.bank is None:
            bufs = [ctx.buffer(np.ascontiguousarray(src[k]).tobytes()) for k in ("pos", "nor", "col", "uv", "idx")]
            vao = ctx.vertex_array(self.prog_main, [(bufs[0], "3f", "aPos"), (bufs[1], "3f", "aNor"), (bufs[2], "4f1", "aCol"),
                                                    (bufs[3], "2f", "aUv")], index_buffer=bufs[4], index_element_size=4)
            self.bank = {"vao": vao, "bufs": bufs}
        if self.mode == "orbit":
            if self.orbit["dist"] > 3200:
                return                                     # 引いて眺めているときは小さすぎて見えない
            c, R = np.array(self.orbit["target"], float), BANK_RANGE + float(self.orbit["dist"]) * 0.8
        else:
            c, R = np.array(self.walk["pos"], float), BANK_RANGE
        if rng:
            c, R = rng[0], min(R, float(rng[1]))
        p = self.prog_main
        S = lambda k, v: self._set(p, k, v)  # noqa: E731
        k = float(wx["cover"])
        S("uBank", (1.0, BANK_SCALE[int(self.snow_opts["amount"])] * k * k * (3 - 2 * k), float(R), 0.0))
        S("uBankC", tuple(map(float, c)))
        S("uMode", 0)
        S("uLayer", 13)
        S("uHas", (1.0, 1.0, 1.0, 0.0))
        S("uFacade", 0.0)
        cells = src["cells"]
        if cells is None:
            self.bank["vao"].render(moderngl.TRIANGLES)
        else:
            first, count, mn, mx = cells
            d = np.maximum(np.maximum(mn[:, [0, 2]] - c[[0, 2]], c[[0, 2]] - mx[:, [0, 2]]), 0.0)
            vis = np.flatnonzero((d * d).sum(1) <= R * R)
            a = 0
            while a < len(vis):                            # となり合う区画は 1 回の描画にまとめる
                b = a
                while b + 1 < len(vis) and vis[b + 1] == vis[b] + 1:
                    b += 1
                f0 = int(first[vis[a]])
                self.bank["vao"].render(moderngl.TRIANGLES, vertices=int(first[vis[b]] + count[vis[b]]) - f0, first=f0)
                a = b + 1
        S("uBank", (0.0, 0.0, 1.0, 0.0))

    # ---------------------------------------------------------------- ミニマップ（真上から見た図）
    def render_topdown(self, cx, cz, radius, px):
        """(cx, cz) を中心に、半径 radius [m] の範囲を真上から描く（北が上・昼・影なし）。
        → 上の行から並んだ RGBA の bytes（px × px）。地図がなければ None"""
        if not self.map:
            return None
        ctx = self.ctx
        t = getattr(self, "_mini", None)
        if not t or t["px"] != px:
            if t:
                for o in t["objs"]:
                    o.release()
            rb, drb = ctx.renderbuffer((px, px), 4, samples=4), ctx.depth_renderbuffer((px, px), samples=4)
            tex = ctx.texture((px, px), 4)
            ms, out = ctx.framebuffer([rb], drb), ctx.framebuffer([tex])
            self._mini = t = {"px": px, "ms": ms, "out": out, "objs": [ms, out, rb, drb, tex]}
        gy = self.height_at(cx, -cz)
        top = gy + max(700.0, 4.0 * radius)
        eye = np.array([cx, top, cz], float)
        vp = ortho(-radius, radius, -radius, radius, 1.0, max(700.0, 4.0 * radius) + 900.0) @ \
            look_at(eye, np.array([cx, gy, cz], float), [0, 0, -1])
        cam = {"eye": eye, "vp": vp, "inv": np.linalg.inv(vp)}
        hour, self.hour = self.hour, 12.5                  # いつも昼の明るさで描く
        sun = self.sun_day()
        self.hour = hour
        t["ms"].use()
        ctx.viewport = (0, 0, px, px)
        t["ms"].clear(0.36, 0.40, 0.43, 1.0, depth=1.0)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST)
        self._scene(cam, sun, 0.0, False, 0.0)
        ctx.copy_framebuffer(t["out"], t["ms"])
        data = t["out"].read(components=4)
        row = px * 4
        return b"".join(data[k:k + row] for k in range(len(data) - row, -1, -row))     # 下の行から → 上の行から

    def _draw_fountains(self, cam, sun, fbo, rng, clip=None):
        if not self.fountains or not self.layer_visible[4] or (self.wx["cover"] > .5 and self.snow_opts["ice"]):
            return
        fbo.depth_mask = False
        self._mask(fbo, False)
        scale = .5 / math.tan(.5*self.fov) / (self.water.OVERSCAN if clip is not None else 1.)
        self.fountains.render(cam, sun, self.tick, fbo.size, scale, self.quality, rng, self.atmosphere, clip)
        self._mask(fbo, True)
        fbo.depth_mask = True

    def _draw_glow(self, cam, fbo, rng, clip=None):
        """夜の灯具まわりの光。水面の反射にも同じ時刻と明るさを渡す。"""
        if not self.glow or self.night_t <= .01 or not self.layer_visible.get(11, True):
            return
        ctx, g = self.ctx, self.prog_glow
        high = self.sapporo and self.shader >= 3
        scale = self.water.OVERSCAN if clip is not None else 1.
        self._set(g, "uVP", glmat(cam["vp"]))
        self._set(g, "uPx", float(fbo.size[1] / (2 * math.tan(self.fov / 2) * scale)))
        self._set(g, "uTime", self.tick)
        self._set(g, "uNight", float(self.night_t))
        self._set(g, "uDrawC", tuple(map(float, rng[0])) if rng else (0.0, 0.0, 0.0))
        self._set(g, "uDraw", float(rng[1]) if rng else 0.0)
        self._set(g, "uDrawW", float(rng[2]) if rng else 1.0)
        self._set(g, "uSapporo", high)
        if high:
            self._set(g, "uEye", tuple(cam["eye"]))
            self._set(g, "uGlowClip", tuple(clip) if clip is not None else (.0,.0,.0,.0))
            self._set(g, "uHaze", float(max(self.wx["rain"], self.wx["fall"])))
            liquid = self.layer_visible[4] and not (self.wx["cover"] > .5 and self.snow_opts["ice"])
            self._set(g, "uGlowLayers", (int(self.layer_visible[9]), int(liquid), int(self.layer_visible[1])))
        ctx.enable(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        fbo.depth_mask = False
        self._mask(fbo, False)
        count = self.glow["all" if high and self.layer_visible[6] else "count"]
        if count:
            self.glow["vao"].render(moderngl.POINTS, vertices=count)
        self._mask(fbo, True)
        fbo.depth_mask = True
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING

    def _water_view(self, cam, sun, size, fog, wx):
        """岸・木・橋の形と点灯中の窓を反転視点から描く。水自身をそこへ映さない。"""
        ctx = self.ctx
        if self.water is None:
            self.water = water.Mirror(ctx)
        if self.fountains is None and self.map and self.map.fountains:
            self.fountains = fountains.Fountains(ctx,self.map.fountains)
        m = self.water
        if not self.targets or not self.map:
            m.plane = None
            return
        if not m.begin(self.map.water_planes, cam, size, self.quality,
                       self.layer_visible["ground"] and self.layer_visible[7], self.layer_visible[4]):
            return
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND | moderngl.DEPTH_TEST)
        self.atmosphere.draw(m.camera, m.fbo.size[1], .0)
        ctx.enable(moderngl.DEPTH_TEST)
        radius = (0.,360.,640.,900.,1200.)[self.quality]
        bounds = self.draw_range()
        if bounds is None or radius < bounds[1]:
            bounds = (cam["eye"], radius, radius*.23)
        main_cache = self._draw_cache
        self._draw_cache = self._water_draw_cache
        self._scene(m.camera, sun, float(self.night_t), self.shadows_on, fog, rng=bounds,
                    wx=dict(wx, clip=m.plane, ssr=False))
        self._draw_fountains(m.camera, sun, m.fbo, bounds, m.plane)
        self._draw_glow(m.camera, m.fbo, bounds, m.plane)
        self._water_draw_cache, self._draw_cache = self._draw_cache, main_cache

    def frame(self, fbo, w, h, dt, *, time_s=None, pixel_offset=None):
        ctx = self.ctx
        self.size = (w, h)
        self.update_walk(dt)
        goal = 1.0 if self.night else 0.0
        sky_active = self.sapporo and self.shader >= 3
        if sky_active:
            self._update_sky_time(dt)
            if self.tracking:
                self._aim()
        elif self._sky_key is not None:
            self.tracking = None
            self._sky_key = self._sky_hour = self._sky_switch = self._sky_transition = None
            self.night_t = goal
        elif self.night_t != goal:
            before = self.night_t > 0.5
            self.night_t = goal if abs(goal - self.night_t) < 0.02 else self.night_t + (goal - self.night_t) * min(dt * 4, 1)
            if (self.night_t > 0.5) != before:
                self.shadow_dirty = True
        self.step_weather(dt)
        sun = self._sun = self.sun()
        cam = self.camera(pixel_offset)
        # 葉・光・噴水・水鏡を同じ瞬間で描く。連番の撮影時だけ再生秒を明示できる。
        tick = self.tick = float(time.time()-self.t0 if time_s is None else time_s)
        if self.map:
            if sky_active:
                if self.map.cars is not None and self.layer_visible.get(9,True):
                    if self.fleet is None:
                        self.fleet = vehicles.Fleet(self,self.map.cars)
                    self.fleet.update(cam["eye"],self.quality,self.magnification)
                if self.foliage is None and self.map.trees is not None and self.layer_visible.get(5,True):
                    self.foliage = foliage.Foliage(ctx,self.map.trees)
                leafless = seasons.calendar(self)[2] > .56
                if self._winter_shadow != leafless:
                    self._winter_shadow = leafless
                    self.shadow_dirty = True
                if precipitation.active(self.wx) and self.quality>0:
                    if self.precipitation is None:
                        self.precipitation = precipitation.Weather(ctx)
                    self.precipitation.update(self,cam["eye"])
            c, R = self.shadow_focus()
            if abs(R / self.shadow_R - 1) > 0.3 or math.hypot(c[0] - self.shadow_c[0], c[2] - self.shadow_c[2]) > self.shadow_R * 0.3:
                self.shadow_dirty = True
            if self.shadows_on and self.shader >= 1:
                force = self.shadow_dirty
                if force:
                    self.render_shadow(sun)
                if sky_active:
                    self._near_shadows(cam,sun,tick,force)
            if sky_active and self.night_t > .0 and self.layer_visible.get(11,True):
                if self.lights is None:
                    self.lights = night_lights.Lights(self)
                self.lights.update(self, cam["eye"], perspective, look_at)
            if sky_active and self.quality > 0 and self.mat_id in self.textures:
                if self.meadow is None:
                    self.meadow = meadow.Meadow(self)
                self.meadow.update(self,cam)
        out_fbo = fbo
        sw, sh = w, h
        if self.bloom_on:
            self._ensure_targets(*self.render_size(w, h))
        if self.targets:
            fbo = self.targets["scene_ms"]     # いったん明るさの上限がない画面に描き、最後に仕上げる
            sw, sh = self.targets["size"]      # 設定によっては画面より細かく（または粗く）描く
        fog = max(1 / (getattr(self,"ground_extent",1000.) * 1.6), self.wx["rain"] / 2400.0, self.wx["fall"] / 1500.0)
        wx = dict(self.wx, grade=self.weather_grade(), ssr=bool(self.targets) and self.shader >= 2,
                  time=tick)
        if sky_active:
            if self.atmosphere is None:
                self.atmosphere = atmosphere.Atmosphere(ctx, getattr(self.map, "origin", None))
            backdrop = .0
            if self.map and self.layer_visible.get(1,True) and self.quality>=1:
                backdrop = max(.91,.00087*self.draw_dist) if self.draw_dist>0. else 39.
            self.atmosphere.update(cam, sun, self.wx, self.quality, self.shader, wx["time"],
                                   self.cloudiness,self.star_intensity,self.magnification,self.trails,
                                   backdrop,self.sky_effect)
            self._water_view(cam, sun, (sw,sh), fog, wx)
        fbo.use()
        ctx.viewport = (0, 0, sw, sh)
        fbo.clear(*sun["horizon"], 0.0 if self.targets else 1.0, depth=1.0)     # α = 濡れた地面が映す強さ（仕上げで使う）
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        # 空
        ctx.disable(moderngl.DEPTH_TEST)
        if sky_active:
            self.atmosphere.draw(cam, sh, 0. if self.targets else 1.)
        else:
            ps = self.prog_sky
            self._set(ps, "uInvVP", glmat(cam["inv"]))
            for k, v in (("uCam", cam["eye"]), ("uSunDir", sun["dir"]), ("uZenith", sun["zenith"]),
                         ("uHorizon", sun["horizon"]), ("uSunCol", sun["col"])):
                self._set(ps, k, tuple(map(float, v)))
            self._set(ps, "uNight", float(self.night_t))
            self._set(ps, "uTime", self.tick)
            self._set(ps, "uOvercast", float(self.wx["oc"]))
            self._set(ps, "uAlpha", 0.0 if self.targets else 1.0)
            self._set(ps, "uShade", int(self.shader))
            self.sky_vao.render(moderngl.TRIANGLES, vertices=3)
        ctx.enable(moderngl.DEPTH_TEST)
        if not self.map:
            if self.targets:
                self._post(out_fbo, w, h)
            return cam
        p = self.prog_main
        S = lambda k, v: self._set(p, k, v)  # noqa: E731
        rng = self.draw_range()
        self._scene(cam, sun, float(self.night_t), bool(self.shadows_on) and self.shader >= 1, fog, float(self.selected), rng, wx)
        if sky_active:
            self._draw_fountains(cam, sun, fbo, rng)
        # 電光時計
        if self.clocks and self.layer_visible.get(11, True):
            S("uMode", 3)
            S("uHas", (1.0, 0.0, 1.0, 0.0))
            S("uColDef", (1.0, 1.0, 1.0, 1.0))
            for c in self.clocks:
                self.update_clock(c)
                c["tex"].use(location=0)
                c["vao"].render(moderngl.TRIANGLES)
            S("uColDef", (0.8, 0.8, 0.8, 1.0))
        # ピン
        if self.pins_visible and self.pins:
            S("uMode", 0)
            S("uDraw", 0.0)                       # ピンは遠くても見せる
            S("uSel", 0.0)
            S("uHas", (1.0, 0.0, 0.0, 0.0))
            for pin in self.pins:
                s = self.pin_scale(pin["pos"])
                M = np.diag([s, s, s, 1.0])
                M[:3, 3] = (pin["pos"][0], pin["pos"][2], -pin["pos"][1])
                S("uModel", glmat(M))
                c = PIN_COLORS.get(pin.get("color"), PIN_COLORS["red"])
                S("uTint", (c[0] / 255, c[1] / 255, c[2] / 255, 1.0))
                self.pin_vao.render(moderngl.TRIANGLES)
            S("uModel", glmat(np.eye(4)))
            S("uTint", (0.0, 0.0, 0.0, 0.0))
        # 夜の光のにじみ
        self._draw_glow(cam, fbo, rng)
        self._precip(cam, sun, fbo, sh)
        if self.targets:
            self._post(out_fbo, w, h)
        return cam

    def _precip(self, cam, sun, fbo, sh):
        """雨粒・雪片を、カメラのまわりに降らせる（建物の向こうの粒は隠れる）"""
        rain, fall = self.wx["rain"], self.wx["fall"]
        if rain <= 0.01 and fall <= 0.01:
            return
        ctx, g = self.ctx, self.prog_precip
        eye = np.asarray(cam["eye"], float)
        p = cam["inv"] @ np.array([0.0, 0.0, 1.0, 1.0])
        fwd = norm(p[:3] / p[3] - eye)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right = norm(right) if np.linalg.norm(right) > 1e-4 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, fwd)
        k = float(self.night_t)
        hor, amb = np.asarray(sun["horizon"], float), np.asarray(sun["amb"], float)
        col_rain = hor * 1.08 * (1 - k) + np.array([0.36, 0.35, 0.36]) * k          # 夜は街の明かりに照らされる
        col_snow = np.array([0.97, 0.98, 1.0]) * min(1.0, float(amb.mean()) * 2.1) * (1 - k) + np.array([0.52, 0.48, 0.46]) * k
        self._set(g, "uVP", glmat(cam["vp"]))
        self._set(g, "uCam", tuple(map(float, eye)))
        self._set(g, "uRight", tuple(map(float, right)))
        self._set(g, "uUp", tuple(map(float, up)))
        self._set(g, "uTime", self.tick)
        self._set(g, "uPxAng", float(2 * math.tan(self.fov / 2) / max(sh, 1)))
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        fbo.depth_mask = False
        self._mask(fbo, False)
        for kind, amt, n, box, col, wind in ((0.0, rain, 18000, 34.0, col_rain, (1.7, 0.0, 0.8)),
                                             (1.0, fall, 16000, 38.0, col_snow, (1.3, 0.0, 0.6))):
            if amt <= 0.01:
                continue
            if self.sapporo and self.shader>=3 and self.quality>0 and self.precipitation is not None:
                self.precipitation.draw(self,cam,right,up,sh,kind,amt,col)
                continue
            self._set(g, "uKind", kind)
            self._set(g, "uAmt", float(min(amt * 1.5, 1.0)))
            self._set(g, "uBox", box)
            self._set(g, "uCol", tuple(map(float, col)))
            self._set(g, "uWind", wind)
            self.precip_vao.render(moderngl.TRIANGLES, vertices=int(n * self.q["precip"] * amt) * 6)
        self._mask(fbo, True)
        fbo.depth_mask = True
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING

    # ---------------------------------------------------------------- 仕上げ（光のにじみ・色の調整）
    def _ensure_targets(self, w, h):
        if self.targets and self.targets["size"] == (w, h):
            return
        ctx = self.ctx
        self._release_targets()
        try:
            t = {"size": (w, h)}
            ms = int(min(self.q["msaa"], ctx.max_samples))
            while True:
                try:
                    t["rb"] = [ctx.renderbuffer((w, h), 4, samples=ms, dtype="f2"), ctx.depth_renderbuffer((w, h), samples=ms),
                               ctx.renderbuffer((w, h), 4, samples=ms, dtype="f2")]      # 色 / 奥行き / 面の向き
                    break
                except Exception:  # noqa: BLE001  （点の数が多すぎて作れないときは、減らして作り直す）
                    if ms <= 0:
                        raise
                    ms = ms // 2 if ms > 2 else 0
            t["msaa"] = ms
            t["scene_ms"] = ctx.framebuffer([t["rb"][0], t["rb"][2]], t["rb"][1])
            t["scene_tex"] = ctx.texture((w, h), 4, dtype="f2")
            t["depth_tex"] = ctx.depth_texture((w, h))
            t["depth_tex"].compare_func = ""
            t["depth_tex"].filter = (moderngl.NEAREST, moderngl.NEAREST)
            t["depth_tex"].repeat_x = t["depth_tex"].repeat_y = False
            t["norm_tex"] = ctx.texture((w, h), 4, dtype="f2")             # 面の向き（映り込み用）
            t["norm_tex"].filter = (moderngl.NEAREST, moderngl.NEAREST)
            t["norm_tex"].repeat_x = t["norm_tex"].repeat_y = False
            t["scene"] = ctx.framebuffer([t["scene_tex"], t["norm_tex"]], t["depth_tex"])
            t["finish"] = ctx.framebuffer([t["scene_tex"]])   # 札幌の反射光を重ねる。法線・深度は読み出し専用。
            t["wet_tex"] = ctx.texture((w, h), 4, dtype="f2")              # 濡れた地面の映り込みを足した絵
            t["wet"] = ctx.framebuffer([t["wet_tex"]])
            aw, ah = max(w // 2, 1), max(h // 2, 1)
            t["ao"] = []
            for k in range(2):                                  # 隅の陰: 計算用とぼかし用
                tex = ctx.texture((aw, ah), 2, dtype="f2")
                tex.filter = (moderngl.NEAREST, moderngl.NEAREST) if k == 0 else (moderngl.LINEAR, moderngl.LINEAR)
                tex.repeat_x = tex.repeat_y = False
                t["ao"].append((tex, ctx.framebuffer([tex]), (aw, ah)))
            rt = ctx.texture((aw, ah), 4, dtype="f2")                  # 散乱光 RGB ＋ 奥行き（半分の解像度）
            rt.filter = (moderngl.LINEAR, moderngl.LINEAR)
            rt.repeat_x = rt.repeat_y = False
            t["rays"] = (rt, ctx.framebuffer([rt]), (aw, ah))
            meter = ctx.texture((32, 32), 4, dtype="f2")
            t["meter"] = (meter, ctx.framebuffer([meter]))
            t["bloom"] = []
            bw, bh = max(w // 2, 1), max(h // 2, 1)
            for _ in range(6):
                tex = ctx.texture((bw, bh), 4, dtype="f2")
                t["bloom"].append((tex, ctx.framebuffer([tex]), (bw, bh)))
                if min(bw, bh) <= 8:
                    break
                bw, bh = max(bw // 2, 1), max(bh // 2, 1)
            for tex in [t["scene_tex"], t["wet_tex"]] + [b[0] for b in t["bloom"]]:
                tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                tex.repeat_x = tex.repeat_y = False
            self.targets = t
        except Exception:  # noqa: BLE001  （古い GPU などで作れなければ、仕上げなしで直接描く）
            self.targets = None
            self.bloom_on = False

    def _release_targets(self):
        t = self.targets
        if not t:
            return
        for o in [t["scene_ms"], t["scene"], t["finish"], t["scene_tex"], t["norm_tex"], t["depth_tex"], t["wet"], t["wet_tex"]] + t["rb"] + \
                [x for b in t["bloom"] + t["ao"] + [t["rays"], t["meter"]] for x in b[:2]]:
            o.release()
        self.targets = None

    def _finish_reflection(self, targets):
        """ガラスと濡れた路面はそれぞれの粗さに合わせる。水面の反射は既に処理済み。"""
        ctx, p = self.ctx, self.prog_gloss
        targets["finish"].use()
        for i, (key, sampler) in enumerate((("wet_tex","uLight"), ("depth_tex","uDepth"), ("norm_tex","uNormals"))):
            targets[key].use(location=i)
            self._set(p, sampler, i)
        projection = self.cam["vp"][[0,1,3], :3]
        self._set(p, "uViewRay", glmat(np.linalg.inv(projection)))
        self._set(p, "uVertical", tuple(map(float,projection[:,1])))
        self._set(p, "uNF", (float(self.cam["near"]),float(self.cam["far"])))
        self._set(p, "uQuality", int(self.quality))
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self.gloss_vao.render(moderngl.TRIANGLES, vertices=3)
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING

    def _meter_sun(self, t):
        """都市の深度と、雲・山を通った光量を円盤の範囲で積分。GPU 内で完結する。"""
        tex, fb = t["meter"]
        fb.use()
        self.atmosphere.bind(self.prog_meter)
        t["depth_tex"].use(location=2)
        self.prog_meter["uDepth"].value = 2
        self.prog_meter["uProject"].write(glmat(self.cam["vp"][[0,1,3], :3]))
        self.post_vao["meter"].render(moderngl.TRIANGLES, vertices=3)
        tex.build_mipmaps()

    def _post(self, out_fbo, w, h):
        ctx, t = self.ctx, self.targets
        ctx.copy_framebuffer(t["scene"], t["scene_ms"])          # マルチサンプルを 1 枚の絵にまとめる
        ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.CULL_FACE)
        night = float(self.night_t)
        shade = int(self.shader)
        ao_on = self.ao_on and self.q["ao"] and shade >= 2
        tw, th = t["size"]                                       # 地図を描いた解像度（画面と違うことがある）
        scene = t["scene_tex"]
        sun = self._sun or self.sun()
        if self.map and self.cam and shade >= 2 and (shade >= 3 or self.wx["wet"] > 0.01 or self.wx["cover"] > 0.01):
            # 濡れた地面（と凍った路面）に、画面に写っている街並みや明かりを映す。「リアル」以上はガラス・車・水面にも映す
            scene.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            scene.build_mipmaps()                                # ざらついた路面には、ぼかした絵を映す
            t["wet"].use()
            scene.use(location=0)
            t["depth_tex"].use(location=1)
            t["norm_tex"].use(location=2)
            pw = self.prog_wet
            self._set(pw, "uScene", 0)
            self._set(pw, "uDepth", 1)
            self._set(pw, "uNorm", 2)
            self._set(pw, "uVP", glmat(self.cam["vp"]))
            self._set(pw, "uInvVP", glmat(self.cam["inv"]))
            self._set(pw, "uCam", tuple(map(float, self.cam["eye"])))
            self._set(pw, "uHorizon", tuple(map(float, sun["horizon"])))
            self._set(pw, "uZenith", tuple(map(float, sun["zenith"])))
            self._set(pw, "uNF", (float(self.cam["near"]), float(self.cam["far"])))
            self._set(pw, "uTime", self.tick)
            self._set(pw, "uNight", night)
            self._set(pw, "uRain", float(self.wx["rain"]))
            self._set(pw, "uSteps", int(self.q["ssr"] * (1.5 if shade >= 4 else 1.0)))
            self._set(pw, "uShade", shade)
            self._set(pw, "uSunDir", tuple(map(float, sun["dir"])))
            self._set(pw, "uSunCol", tuple(map(float, sun["col"])))
            self._set(pw, "uOvercast", float(self.wx["oc"]))
            self.shadow_tex.use(location=9)
            self._set(pw, "uCityShadow", 9)
            self._reflection_uniforms(pw, sun)
            self.wet_vao.render(moderngl.TRIANGLES, vertices=3)
            scene.filter = (moderngl.LINEAR, moderngl.LINEAR)
            if self.sapporo and shade>=3:
                self._finish_reflection(t)
            else:
                scene = t["wet_tex"]
        if ao_on:                                                # 隅の陰（半分の解像度）
            (a_tex, a_fb, a_size), (b_tex, b_fb, _) = t["ao"]
            a_fb.use()
            t["depth_tex"].use(location=0)
            self._set(self.prog_ao, "uDepth", 0)
            self._set(self.prog_ao, "uTan", self.cam["tan"])
            self._set(self.prog_ao, "uNF", (self.cam["near"], self.cam["far"]))
            self._set(self.prog_ao, "uPx", (1.0 / a_size[0], 1.0 / a_size[1]))
            self.post_vao["ao"].render(moderngl.TRIANGLES, vertices=3)
            b_fb.use()
            a_tex.use(location=0)
            self._set(self.prog_aoblur, "uSrc", 0)
            self._set(self.prog_aoblur, "uTexel", (1.0 / a_size[0], 1.0 / a_size[1]))
            self.post_vao["aoblur"].render(moderngl.TRIANGLES, vertices=3)
        # 太陽の光の筋（「写実」だけ）とレンズフレア（「リアル」以上）: 太陽が画面の中か近くにあって、晴れた昼のとき
        ray_amt, sun_uv = 0.0, (0.5, 0.5, 0.0)
        if shade >= 3 and self.map and self.cam and night < 0.5 and self.wx["oc"] < 0.98:
            direction = sun["sun"] if self.sapporo else sun["dir"]
            q = self.cam["vp"] @ np.append(direction, .0)
            if q[3] > 0:
                u, v = float(q[0] / q[3]) * 0.5 + 0.5, float(q[1] / q[3]) * 0.5 + 0.5
                if -0.4 < u < 1.4 and -0.4 < v < 1.4:
                    sun_uv = (u, v, 1.0 if (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0) else 0.0)
                    ray_amt = (1.0 - self.wx["oc"]) * (1.0 - 2.0 * night) * min(max(float(sun["dir"][1]) * 6.0, 0.0), 1.0)
        beams = False
        flare = (1.0 if shade >= 4 else 0.75) * ray_amt * sun_uv[2]
        if self.sapporo and self.map and shade >= 3:
            # 望遠で円盤の中心が先に画面外へ出ても、見える部分の光は残す。
            radius = .5*sun["sun_size"]/self.cam["tan"][1]
            margin = min(sun_uv[0], 1.-sun_uv[0], sun_uv[1], 1.-sun_uv[1])
            flare = (1. if shade >= 4 else .75)*ray_amt if self.flare_on and margin > -radius else .0
            if flare > .0:
                self._meter_sun(t)
                self._set(self.prog_comp, "uDiskHeight", radius)
            if self.quality > 0 and self.shadows_on:
                if self.aerial is None:
                    self.aerial = aerial_light.Aerial(ctx)
                beams = self.aerial.draw(self, sun)
        elif ray_amt > 0.0 and shade >= 4:
            r_tex, r_fb, _rs = t["rays"]
            r_fb.use()
            t["depth_tex"].use(location=0)
            self._set(self.prog_rays, "uDepth", 0)
            self._set(self.prog_rays, "uSunUv", sun_uv)
            self._set(self.prog_rays, "uAspect", tw / max(th, 1))
            self.post_vao["rays"].render(moderngl.TRIANGLES, vertices=3)
        # 明るい部分を取り出して縮小を繰り返す
        src, (sw, sh) = scene, (tw, th)
        for i, (tex, fb, size) in enumerate(t["bloom"] if shade >= 1 else []):
            fb.use()
            src.use(location=0)
            self._set(self.prog_down, "uSrc", 0)
            self._set(self.prog_down, "uTexel", (1.0 / sw, 1.0 / sh))
            self._set(self.prog_down, "uThreshold", (1.0 - 0.3 * night) if i == 0 else -1.0)
            self.post_vao["down"].render(moderngl.TRIANGLES, vertices=3)
            src, (sw, sh) = tex, size
        # 小さい方から広げながら足し込む
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        for i in range(len(t["bloom"]) - 1 if shade >= 1 else 0, 0, -1):
            tex, _fb, size = t["bloom"][i]
            t["bloom"][i - 1][1].use()
            tex.use(location=0)
            self._set(self.prog_up, "uSrc", 0)
            self._set(self.prog_up, "uTexel", (1.0 / size[0], 1.0 / size[1]))
            self._set(self.prog_up, "uGain", 0.85)
            self.post_vao["up"].render(moderngl.TRIANGLES, vertices=3)
        ctx.disable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING
        # 合成
        out_fbo.use()
        ctx.viewport = (0, 0, w, h)
        scene.use(location=0)
        t["bloom"][0][0].use(location=1)
        self._set(self.prog_comp, "uScene", 0)
        self._set(self.prog_comp, "uBloom", 1)
        self._set(self.prog_comp, "uBloomAmt", (0.14 + 0.2 * night) if shade >= 1 else 0.0)
        self._set(self.prog_comp, "uShade", shade)
        self._set(self.prog_comp, "uSapporo", bool(self.sapporo and shade >= 3))
        t["meter"][0].use(location=5)
        self._set(self.prog_comp, "uMeter", 5)
        t["rays"][0].use(location=3)
        self._set(self.prog_comp, "uRays", 3)
        self._set(self.prog_comp, "uRayAmt", 0.75 * ray_amt if shade >= 4 and not self.sapporo else 0.0)
        self._set(self.prog_comp, "uBeams", bool(beams))
        if beams:
            self._set(self.prog_comp, "uBeamNF", (self.cam["near"],self.cam["far"]))
        self._set(self.prog_comp, "uFlare", flare)
        t["depth_tex"].use(location=4)
        self._set(self.prog_comp, "uDepthF", 4)
        self._set(self.prog_comp, "uAspect", tw / max(th, 1))
        self._set(self.prog_comp, "uSunUv", sun_uv)
        self._set(self.prog_comp, "uSunCol", tuple(map(float, sun["col"])))
        self._set(self.prog_comp, "uNight", night)
        t["ao"][1][0].use(location=2)
        self._set(self.prog_comp, "uAO", 2)
        ao_strength = (0.37 - 0.13 * night) if self.sapporo and shade >= 3 else (0.85 - 0.3 * night)
        self._set(self.prog_comp, "uAOAmt", ao_strength if ao_on else 0.0)
        self.post_vao["comp"].render(moderngl.TRIANGLES, vertices=3)
        ctx.enable(moderngl.DEPTH_TEST)
        if self.sapporo and shade >= 3 and self.star_guide_enabled and self.make_star_labels and night > .0:
            if self.guide is None:
                self.guide = star_guide.Guide(ctx,self.atmosphere.star_directions,self.make_star_labels)
            self.guide.draw(self.cam,self.atmosphere,t["depth_tex"],(w,h))
