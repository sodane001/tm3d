"""映り込み用に都心の外壁、屋根、木や車を区画ごとに引けるようにする（GL 3.3）。

画面の外や物陰の面に当たったときも、元の三角形の窓割り、壁の色、建物 ID
を参照できる。小物は画面内の反射に任せる。頂点は地図の ENU から描画座標へ。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import vehicles


CELL = 8.0
TABLE_WIDTH = 2048
MAX_FACES = 1_100_000
MAX_REFS = 8_000_000


def _gl(p):
    return np.stack((p[..., 0], p[..., 2], -p[..., 1]), axis=-1)


def _rgb(c):
    # RGB 8 bit × 3 は float32 の仮数にぴったり収まる。
    return c[:, 0].astype('f4') * 65536 + c[:, 1].astype('f4') * 256 + c[:, 2]


def _buildings(m, light):
    """1 面 = 5 画素。原点と 2 辺、色・建物 ID・窓割り、UV と空の見える割合。"""
    if m.features is None or m.colors is None or not len(m.indices):
        return
    # 郊外の簡易モデルと窓台・手すりは除外。地面の高さは別途ライトマップから引く。
    if m.name.startswith(("建物（周辺）", "外装 ")):
        return
    simple = m.name.startswith("建物（屋根")
    for tri in np.array_split(m.indices.reshape(-1, 3), 1 + len(m.indices) // 600_000):
        if simple and m.normals is not None:
            i = tri[:, 0]
            tri = tri[(m.colors[i, 3] == 255) | (m.normals[i, 2] > .7)]
        p = m.positions[tri]
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        # 小さな庇、室外機などを間引く。都心の本体では窓の脇の細い面も残す。
        area = np.linalg.norm(cross, axis=1) * .5
        keep = area >= (5.0 if simple else 1.5 if m.name == "札幌の建築細部" else .55)
        if not keep.any():
            continue
        tri = tri[keep]
        p = _gl(p[keep])
        i = tri[:, 0]
        out = np.zeros((len(i), 5, 4), 'f4')
        out[:, 0, :3], out[:, 0, 3] = p[:, 0], _rgb(m.colors[i])
        out[:, 1, :3], out[:, 1, 3] = p[:, 1] - p[:, 0], m.features[i]
        out[:, 2, :3] = p[:, 2] - p[:, 0]
        # -1: 窓なし、0: 用途による窓、正: uFacTex の番号
        alpha = m.colors[i, 3].astype('i4')
        out[:, 2, 3] = np.where(alpha == 255, 0, -1)
        if m.uvs is not None and not m.texture:
            out[:, 2, 3] = np.where(alpha == 255, m.features[i].astype('i4') + 256,
                                     np.where((alpha > 0) & (alpha <= 170), alpha, -1))
            uv = m.uvs[tri]
            out[:, 3, :2] = uv[:, 0]
            out[:, 3, 2:] = uv[:, 1] - uv[:, 0]
            out[:, 4, :2] = uv[:, 2] - uv[:, 0]
        out[:, 4, 2] = light[tri, 3].mean(1) / 255 if light is not None else .8
        yield out, p.min(1), p.max(1)


def _crowns(m):
    """1 本の木に幹 1 本と、向きや大きさの異なる枝葉の立体を割り当てる。"""
    if m.colors is None or not len(m.positions):
        return
    c = m.colors
    leaf = c[:, 1] > c[:, 0] * np.float32(1.06)
    # 各連続区間の先頭と末尾を使い、幹を境にして木ごとの外形を得る。
    spans = np.flatnonzero(np.diff(leaf, prepend=False, append=False)).reshape(-1, 2)
    spans = spans[spans[:, 1] - spans[:, 0] >= 12]
    if not len(spans):
        return
    idx = spans.ravel()
    last = idx[-1] == len(c)
    idx = idx[:-1] if last else idx
    lo = np.minimum.reduceat(m.positions, idx, axis=0)[::2]
    hi = np.maximum.reduceat(m.positions, idx, axis=0)[::2]
    size = hi - lo
    ok = (size.min(1) > .5) & (size.max(1) < 30)
    if not ok.any():
        return
    a = _gl((lo[ok] + hi[ok]) * .5)
    radius = np.abs(_gl(size[ok])) * .5
    data = np.zeros((len(a), 5, 4), 'f4')
    data[:, 0, :3] = a
    data[:, 0, 3] = _rgb(np.maximum.reduceat(c[:, :3], idx, axis=0)[::2][ok])
    data[:, 1, :3] = 1.0 / radius
    data[:, 1, 3] = -1   # 建物 ID の代わりに、木であることを示す
    # 幹の一番下の輪から根元と太さを得る。種類によって輪の頂点数が異なる。
    starts = np.r_[0,spans[:-1,1]][ok]
    stems = spans[ok,0]-starts
    for sides, mask in ((5,(stems!=66) & (stems!=125)),(6,stems==66),(7,stems==125)):
        ids = starts[mask,None] + np.arange(sides)
        ring = _gl(m.positions[np.minimum(len(c)-1, ids)])
        root = ring.mean(axis=1)
        r = np.linalg.norm((ring[:,0]-root)[:,::2],axis=1)
        data[mask,2,:3] = root-a[mask]
        data[mask,2,3] = np.clip(r*.76, .05, .55)
    # 既知の頂点構成と異なる場合にも根元から樹冠までを結ぶ。
    data[:,3,1] = -.40 * radius[:,1]
    data[:,4] = (1., .0, .65, .33)
    root = a+data[:,2,:3]
    yield data, np.minimum(root-.55,a-1.4*radius), np.maximum(root+.55,a+1.4*radius)


@lru_cache(maxsize=1)
def _canopy():
    """参照表の末尾 108 行を 96³ 格子に使用。1 数値に 3 種の木の距離を詰める。"""
    with np.load(Path(__file__).with_name("data")/"canopy.npz") as f:
        full, bare, evergreen = f["table"]
    data = full.astype("f4") + bare.astype("f4")*256 + evergreen.astype("f4")*65536
    return data.reshape(108,TABLE_WIDTH,4)


def _vehicles(m):
    """車も画面外から窓に映る。鏡像用に向き、接地面、前後の窓の傾きを記録。"""
    if m.name != vehicles.NAME:
        return
    parts = vehicles.identify(dict(col=m.colors, pos=_gl(m.positions), uv=m.uvs), tag_vertices=False)
    if parts is None:
        return
    kind, cars = parts
    spec = np.asarray(vehicles.TYPES, dtype="f4")[kind]
    size = cars[:,5:7] * spec[:,:2]
    extent = .5*size
    front = np.abs(cars[:,3:5])
    xz = extent[:,:1]*front + extent[:,1:]*front[:,::-1]
    center = cars[:,:3]
    data = np.zeros((len(cars),5,4),"f4")
    data[:,0,:3] = center
    data[:,0,3] = _rgb(np.rint(cars[:,8:11]*255))
    data[:,1,0] = extent[:,0]
    data[:,1,1] = np.maximum(spec[:,5], np.where(kind==4,2.76,.0))
    data[:,1,2] = extent[:,1]
    data[:,1,3] = -2.
    data[:,2,:] = cars[:,(3,4,7,11)]
    data[:,3,:] = size[:,:1]*spec[:,6:10]
    data[:,4,0] = spec[:,4]
    data[:,4,1] = spec[:,2]
    data[:,4,2] = .65
    data[:,4,3] = spec[:,3]*cars[:,5]
    margin = np.column_stack((xz[:,0],np.ones(len(xz),"f4"),xz[:,1]))
    yield data, center-margin, center+margin


def _table(data, width):
    h = (len(data) + width - 1) // width
    t = np.zeros((h * width, data.shape[1]), dtype='f4')
    t[:len(data)] = data
    return t.reshape(h, width, -1)


def _overlap(face, ix, iz, origin, faces, large):
    """屋根の細長い三角形が斜めに横切る区画だけを残す。投影面積が 0 の壁も扱う。"""
    keep = np.ones(len(face), bool)
    # 水平・垂直の分離軸は既に検査済み。残りは三辺に垂直な軸。
    half = CELL * .5
    for batch in np.array_split(np.flatnonzero(large[face]), 1 + len(face) // 300_000):
        ids = face[batch]
        dx = ix[batch].astype('f4') * CELL + (origin[0] + half) - faces[ids, 0, 0]
        dz = iz[batch].astype('f4') * CELL + (origin[1] + half) - faces[ids, 0, 2]
        ux, uz = faces[ids, 1, 0], faces[ids, 1, 2]
        vx, vz = faces[ids, 2, 0], faces[ids, 2, 2]
        det = ux * vz - uz * vx

        def hit(w, x, z):
            margin = (np.abs(x) + np.abs(z)) * (half + .008)
            return (np.minimum(det, .0) - margin <= w) & (np.maximum(det, .0) + margin >= w)

        a, b = ux * dz - uz * dx, dx * vz - dz * vx
        keep[batch] = hit(a, ux, uz) & hit(b, vx, vz) & hit(det - a - b, vx - ux, vz - uz)
    return keep


def _align_trees(faces, trees):
    """岸辺の標高を調整した木についても、鏡像と本体の高さを一致させる。"""
    if trees is None:
        return
    ids = np.flatnonzero(faces[:,1,3] == -1.)
    if len(ids) != len(trees):
        return
    faces[ids,0,1] = trees[:,1]
    faces[ids,3,:3] = trees[:,12:15]
    faces[ids,3,3] = trees[:,7]
    faces[ids,4,0] = np.cos(trees[:,3])
    faces[ids,4,1] = np.sin(trees[:,3])
    faces[ids,4,2] = trees[:,11]
    faces[ids,4,3] = trees[:,15]


def pack(reflection, trees, cars=None):
    """高さ順に並べた面を 8 枚ごとにまとめ、束の下端より低い光線を一度に棄却する。"""
    if reflection is None:
        return None
    grid, face, data, bounds = reflection
    cells = grid.reshape(-1, 4)
    active = np.flatnonzero(cells[:, 1] > .0)
    first = cells[active, 0].astype('i4')
    count = cells[active, 1].astype('i4')
    faces = data.reshape(-1, 5, 4)
    _align_trees(faces, trees)
    car = faces[:,1,3] == -2.
    if cars is not None and np.count_nonzero(car) == len(cars[1]):
        rows = cars[1]
        faces[car,0,1] = rows[:,1]
        faces[car,2,2:] = rows[:,(7,11)]
        faces[car,4,2] = rows[:,15]
    y = faces[:, 0, 1]
    yb, yc = faces[:, 1, 1], faces[:, 2, 1]
    lo = y + np.minimum(np.minimum(yb, yc), .0)
    hi = y + np.maximum(np.maximum(yb, yc), .0)
    leaf = faces[:,1,3] == -1.
    lo[leaf] = y[leaf] + np.minimum(yc[leaf], -1.4/yb[leaf])
    hi[leaf] = y[leaf] + 1.4/yb[leaf]
    slope = np.abs(faces[car,2,2:])
    margin = np.sum(slope*faces[car,1,:3][:,::2],axis=1)
    lo[car] = y[car]-margin
    hi[car] = y[car]+yb[car]+margin
    lo, hi = lo[face] - .01, hi[face] + .01
    cells[active, 2] = np.minimum.reduceat(lo, first)
    cells[active, 3] = np.maximum.reduceat(hi, first)
    # 小さな区画には参照だけを 4 個ずつ並べる。複雑な区画では 2 画素ごとに
    # 見出しを 1 画素挿入する。各束を飛ばすと面と色の表に一度も触らずに済む。
    n = (count + 7) // 8
    base = ((count + 3) // 4 + np.where(n > 1, n, 0)).astype('i4')
    refs = np.full((int(base.sum()), 4), -1., 'f4')
    base = base.cumsum(dtype='i4') - base
    cells[active, 0] = base
    idx = np.repeat(np.arange(len(active), dtype='i4'), count)
    d = np.arange(len(face), dtype='i4') - first[idx]
    header = np.where(n[idx] > 1, 1 + d // 8, 0)
    refs.ravel()[(base[idx] + header) * 4 + d] = face
    start = np.flatnonzero((d % 8) == 0)
    multi = header[start] > 0
    j = start[multi]
    h = base[idx[j]] + (d[j] // 8) * 3
    refs[h, 0] = np.minimum.reduceat(lo, start)[multi]
    refs[h, 1] = np.maximum.reduceat(hi, start)[multi]
    table = _table(refs, TABLE_WIDTH)
    if leaf.any():
        table = np.concatenate((table, _canopy()))
    return grid, table, data, bounds


def prepare(tm):
    """(区画表、面への参照、面の表、原点と格子間隔)。大き過ぎるときは画面内の反射のみ。"""
    bounds = (tm.meta.get("style") or {}).get("ground_bounds")
    if not bounds or len(bounds) != 4:
        return None
    x0, y0, x1, y1 = map(float, bounds)
    nx, nz = int(np.ceil((x1 - x0) / CELL)), int(np.ceil((y1 - y0) / CELL))
    if min(nx, nz) < 1 or max(nx, nz) > 2048 or nx * nz > 1_000_000:
        return None
    origin = np.array([x0, -y1], 'f4')
    light = {s.mesh: s.light for s in tm.surfaces}
    faces, low, high = [], [], []
    n = 0
    for i, m in enumerate(tm.meshes):
        if m.layer not in (1, 5, 9):
            continue
        if m.layer == 1:
            parts = _buildings(m, light.get(i))
        elif m.layer == 5:
            parts = _crowns(m)
        else:
            parts = _vehicles(m)
        for data, lo, hi in parts:
            n += len(data)
            if n > MAX_FACES:
                return None
            faces.append(data)
            low.append(lo)
            high.append(hi)
    if not n:
        return None
    lo, hi = np.concatenate(low), np.concatenate(high)
    # 各面の水平包囲箱と重なる区画に、同じ面への参照を書き込む。
    mn = np.floor((lo[:, (0, 2)] - origin) / CELL).astype('i4')
    mx = np.floor((hi[:, (0, 2)] - origin) / CELL).astype('i4')
    mn = np.maximum(mn, 0)
    mx = np.minimum(mx, np.array((nx - 1, nz - 1), 'i4'))
    span = np.maximum(mx - mn + 1, 0)
    sizes = span[:, 0] * span[:, 1]
    count = int(sizes.sum())
    if not (0 < count <= MAX_REFS):
        return None
    face = np.repeat(np.arange(n, dtype='i4'), sizes)
    offset = np.arange(count, dtype='i4') - (sizes.cumsum(dtype='i4') - sizes)[face]
    ix = mn[face, 0] + offset % span[face, 0]
    iz = mn[face, 1] + offset // span[face, 0]
    data = _table(np.concatenate(faces).reshape(-1, 4), 512 * 5)
    packed = data.reshape(-1, 5, 4)
    large = (np.maximum(hi[:, 0] - lo[:, 0], hi[:, 2] - lo[:, 2]) > 4.) & (packed[:n, 1, 3] >= 0)
    keep = _overlap(face, ix, iz, origin, packed, large)
    cell, face = (iz * nx + ix)[keep], face[keep]
    count = len(face)
    if not count:
        return None
    # 中心の高さを半メートル刻みにし、同じ階の窓や鉄骨をなるべく同じ束に入れる。
    y = np.clip((hi[:, 1] + lo[:, 1]) + 1024., 0., 4095.).astype('u4')
    order = (cell.astype('u4') * 4096 + y[face]).argsort(kind="stable")
    cell, face = cell[order], face[order]
    start = np.flatnonzero(np.diff(cell, prepend=-1))
    grid = np.zeros((nz * nx, 4), 'f4')
    active = cell[start]
    grid[active, 0] = start
    grid[active, 1] = np.diff(start, append=count)
    return grid.reshape(nz, nx, 4), face, data, (x0, -y1, CELL)
