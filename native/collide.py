"""歩行モードの当たり判定。

地図のメッシュから「壁」（立った面を真上から見た線分）と「床」（上に乗れる面）を取り出し、4 m のマスに登録しておく。
歩くときは、体（半径 0.32 m・高さ 1.7 m の円柱）が壁にめり込まないように押し戻す。

- 壁には高さの範囲がある。足元より 0.32 m 以上高く、頭より低い所にあるものだけが当たる（低い段は越え、跳べば低い物の上を通れる）。
- 建物の壁は表からだけ当たる（建物の中から歩き始めても、外へ出られる）。車・柱・ベンチなどは両側から当たる。
- 床（車の屋根・ベンチ・噴水の縁・橋）には上に乗れる。
- 除雪の雪山は、表示しているときだけ当たる（雪の量で高さが変わる）。
- 水面（地面の材質が「水」の所）には入れない（凍っているときは歩ける）。

座標は描画と同じ（x = 東, y = 上, z = 南）。
"""
from __future__ import annotations

import math

import numpy as np

CELL = 4.0            # マスの大きさ（m）
RADIUS = 0.32         # 体の半径
BODY = 1.7            # 体の高さ
STEP = 0.32           # またいで越えられる段の高さ
REACH = 3.6           # これより高い所から始まる壁は、歩いても跳んでも届かないので登録しない
WALL_NY = 0.5         # 面の向きの上下成分がこれより小さければ「壁」
SOLID_LAYERS = (1, 5, 6, 9, 10, 11)       # 当たる物: 建物・木の幹・高架やベンチや水盤・車・看板・街灯や信号機
FLOOR_LAYERS = (6, 9)                      # 上に乗れる物
WATER_MAT = 15
BANK_PAD = 0.38       # 雪山の尾根の線から、この幅までは入れない


def ground_fn(heightfields):
    """標高の格子 → 関数 g(x, z)（配列）。Renderer.height_at と同じ補間"""
    hfs = [(tuple(float(v) for v in b), np.asarray(h, "f4")) for b, h in heightfields]

    def sample(b, h, x, y):
        x0, y0, x1, y1 = b
        ny, nx = h.shape
        fx = np.minimum((x - x0) / (x1 - x0) * (nx - 1), nx - 1.001)
        fy = np.minimum((y - y0) / (y1 - y0) * (ny - 1), ny - 1.001)
        c, r = np.maximum(fx.astype(np.int64), 0), np.maximum(fy.astype(np.int64), 0)
        tx, ty = (fx - c).astype("f4"), (fy - r).astype("f4")
        return h[r, c] * (1 - tx) * (1 - ty) + h[r, c + 1] * tx * (1 - ty) + h[r + 1, c] * (1 - tx) * ty + h[r + 1, c + 1] * tx * ty

    def g(x, z):
        x = np.asarray(x, "f8")
        y = -np.asarray(z, "f8")
        out = np.zeros(x.shape, "f4")
        if not hfs:
            return out
        left = np.ones(x.shape, bool)
        for b, h in hfs:
            m = left & (x >= b[0]) & (x <= b[2]) & (y >= b[1]) & (y <= b[3])
            if m.any():
                out[m] = sample(b, h, x[m], y[m])
                left &= ~m
        if left.any():
            b, h = hfs[0]
            out[left] = sample(b, h, np.clip(x[left], b[0], b[2]), np.clip(y[left], b[1], b[3]))
        return out
    return g


def _index(minx, minz, maxx, maxz):
    """それぞれの物が重なるマスを全部ならべる → (マスの番号（昇順）, 始まり, 物の番号)"""
    ix0, ix1 = np.floor(minx / CELL).astype(np.int64), np.floor(maxx / CELL).astype(np.int64)
    iz0, iz1 = np.floor(minz / CELL).astype(np.int64), np.floor(maxz / CELL).astype(np.int64)
    nx = ix1 - ix0 + 1
    cnt = nx * (iz1 - iz0 + 1)
    item = np.repeat(np.arange(len(minx), dtype=np.int64), cnt)
    off = np.arange(len(item), dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    nxi = nx[item]
    key = ((ix0[item] + off % nxi + (1 << 20)) << 22) | (iz0[item] + off // nxi + (1 << 20))
    order = np.argsort(key, kind="stable")
    key = key[order]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    return key[first], np.append(np.flatnonzero(first), len(key)).astype(np.int64), item[order].astype(np.int32)


def _lookup(index, x, z, pad):
    """(x, z) のまわり pad に重なるマスに登録された物の番号"""
    ukey, start, item = index
    if len(ukey) == 0:
        return None
    ix0, ix1 = int(math.floor((x - pad) / CELL)), int(math.floor((x + pad) / CELL))
    iz0, iz1 = int(math.floor((z - pad) / CELL)), int(math.floor((z + pad) / CELL))
    out = []
    for ix in range(ix0, ix1 + 1):
        for iz in range(iz0, iz1 + 1):
            k = ((ix + (1 << 20)) << 22) | (iz + (1 << 20))
            i = int(np.searchsorted(ukey, k))
            if i < len(ukey) and ukey[i] == k:
                out.append(item[start[i]:start[i + 1]])
    if not out:
        return None
    return out[0] if len(out) == 1 else np.concatenate(out)


def _walls_of(pos, nor, tri, ground, min_h=0.04):
    """三角形のうち立った面を、真上から見た線分にする → (n, 8): ax, az, bx, bz, nx, nz, y0, y1"""
    P = pos[tri]                                            # (n, 3, 3)
    gn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])     # 形から決まる面の向き（長さ = 面積 × 2）
    area = np.linalg.norm(gn, axis=1)
    N = nor[tri].sum(1) if nor is not None else gn
    flip = (N * gn).sum(1) < 0
    gn[flip] *= -1                                          # 頂点の法線と同じ側を表にする
    ok = area > 1e-5
    gl = np.maximum(area, 1e-9)
    ny = gn[:, 1] / gl
    hl = np.hypot(gn[:, 0], gn[:, 2])
    ok &= (np.abs(ny) < WALL_NY) & (hl > 1e-6)
    y0, y1 = P[:, :, 1].min(1), P[:, :, 1].max(1)
    ok &= (y1 - y0) > min_h
    P, gn, hl, y0, y1 = P[ok], gn[ok], hl[ok], y0[ok], y1[ok]
    if len(P) == 0:
        return np.zeros((0, 8), "f4")
    g = ground(P[:, :, 0].mean(1), P[:, :, 2].mean(1))
    ok = (y1 > g + STEP * 0.8) & (y0 < g + REACH)
    P, gn, hl, y0, y1 = P[ok], gn[ok], hl[ok], y0[ok], y1[ok]
    nx, nz = gn[:, 0] / hl, gn[:, 2] / hl
    tx, tz = -nz, nx
    s = P[:, :, 0] * tx[:, None] + P[:, :, 2] * tz[:, None]
    d = (P[:, :, 0] * nx[:, None] + P[:, :, 2] * nz[:, None]).mean(1)
    s0, s1 = s.min(1), s.max(1)
    W = np.column_stack([tx * s0 + nx * d, tz * s0 + nz * d, tx * s1 + nx * d, tz * s1 + nz * d, nx, nz, y0, y1]).astype("f4")
    W = W[(s1 - s0) > 0.02]
    if len(W) > 1:
        # 四角い面は三角形 2 枚 → 同じ線分が続けて出るので 1 本にする
        same = (np.abs(W[1:, :4] - W[:-1, :4]).max(1) < 0.02) & (np.abs(W[1:, 6:] - W[:-1, 6:]).max(1) < 0.3)
        keep = np.ones(len(W), bool)
        keep[1:] = ~same
        W = W[keep]
    return W


def _split(W, extra=None):
    """長い線分をマスの大きさまでに区切る"""
    L = np.hypot(W[:, 2] - W[:, 0], W[:, 3] - W[:, 1])
    k = np.maximum(np.ceil(L / CELL), 1).astype(np.int64)
    if (k == 1).all():
        return W, extra
    rep = np.repeat(np.arange(len(W)), k)
    j = (np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)).astype("f4")
    kk = k[rep].astype("f4")
    t0, t1 = (j / kk)[:, None], ((j + 1) / kk)[:, None]
    A, B = W[rep, 0:2], W[rep, 2:4]
    out = W[rep].copy()
    out[:, 0:2] = A + (B - A) * t0
    out[:, 2:4] = A + (B - A) * t1
    return out, (extra[rep] if extra is not None else None)


class Collision:
    def __init__(self):
        self.walls = np.zeros((0, 8), "f4")     # ax, az, bx, bz, nx, nz, y0, y1
        self.one = np.zeros(0, bool)            # 表からだけ当たる壁（建物）
        self.windex = (np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, np.int32))
        self.floors = np.zeros((0, 9), "f4")    # 三角形の 3 頂点（x, y, z）
        self.findex = self.windex
        self.bank = np.zeros((0, 6), "f4")      # 雪山の尾根: ax, az, bx, bz, 足元の高さ, 山の高さ（倍率 1 のとき）
        self.bindex = self.windex
        self.bank_scale = 0.0                   # 雪山の高さの倍率（0 = 雪山なし）
        self.mat = None                         # 地面の材質（水面の判定）
        self.mat_b = (0.0, 0.0, 1.0, 1.0)
        self.water_block = True
        self.ground = None
        self.stats = {}

    # ------------------------------------------------------------ 問い合わせ
    def is_water(self, x, z):
        if self.mat is None:
            return False
        x0, y0, x1, y1 = self.mat_b
        H, W = self.mat.shape
        u, v = int((x - x0) / (x1 - x0) * W), int((y1 + z) / (y1 - y0) * H)
        return 0 <= u < W and 0 <= v < H and self.mat[v, u] == WATER_MAT

    def floor(self, x, z, top):
        """(x, z) の真下にある床のうち、高さが top 以下でいちばん高いもの（なければ None）"""
        c = _lookup(self.findex, x, z, 0.0)
        if c is None:
            return None
        T = self.floors[c]
        ax, az, bx, bz, cx, cz = T[:, 0], T[:, 2], T[:, 3], T[:, 5], T[:, 6], T[:, 8]
        den = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz)
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        u = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / den
        v = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / den
        w = 1.0 - u - v
        y = u * T[:, 1] + v * T[:, 4] + w * T[:, 7]
        ok = (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4) & (y <= top)
        return float(y[ok].max()) if ok.any() else None

    def _candidates(self, x, z, feet):
        """(x, z) の近くで、いまの足元の高さで当たる壁 → (ax, az, bx, bz, nx, nz, 表だけ, 幅の足し分)"""
        parts = []
        c = _lookup(self.windex, x, z, RADIUS + 0.15)
        if c is not None:
            W = self.walls[c]
            m = (W[:, 7] > feet + STEP) & (W[:, 6] < feet + BODY)
            if m.any():
                W = W[m]
                parts.append((W[:, :6].astype("f8"), self.one[c][m], np.zeros(len(W))))
        if self.bank_scale > 0.0 and len(self.bank):
            c = _lookup(self.bindex, x, z, RADIUS + BANK_PAD + 0.15)
            if c is not None:
                B = self.bank[c]
                m = (B[:, 4] + B[:, 5] * self.bank_scale > feet + STEP) & (B[:, 4] - 0.3 < feet + BODY)
                if m.any():
                    B = B[m].astype("f8")
                    tx, tz = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
                    ln = np.maximum(np.hypot(tx, tz), 1e-6)
                    parts.append((np.column_stack([B[:, :4], tz / ln, -tx / ln]), np.zeros(len(B), bool), np.full(len(B), BANK_PAD)))
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))

    def move(self, x0, z0, x1, z1, feet, raised=False):
        """(x0, z0) から (x1, z1) へ動こうとしたときの、実際の行き先。feet = 足元の高さ、raised = 床の上にいる"""
        cand = self._candidates(x1, z1, feet)
        x, z = float(x1), float(z1)
        if cand is not None:
            W, one, pad = cand
            ax, az, bx, bz, nx, nz = (W[:, i] for i in range(6))
            d0 = (x0 - ax) * nx + (z0 - az) * nz
            back = d0 < 0
            two = ~one
            sgn = np.where(two & back, -1.0, 1.0)             # 両側から当たる壁は、いまいる側を表にする
            nx, nz, d0 = nx * sgn, nz * sgn, d0 * sgn
            # 表からだけ当たる壁は、裏にいるときは無視（建物の中から出られる）。
            # 壁のすぐ裏（5 cm 以内）にいるときは、表へ戻る動きだけ当てる（奥へ進む動きは止めない）
            d1 = (x1 - ax) * nx + (z1 - az) * nz
            act = two | (d0 >= 0.0) | ((d0 > -0.05) & (d1 >= d0))
            if act.any():
                ax, az, bx, bz, nx, nz, pad = ax[act], az[act], bx[act], bz[act], nx[act], nz[act], pad[act]
                tx, tz = bx - ax, bz - az
                L2 = np.maximum(tx * tx + tz * tz, 1e-9)
                R = RADIUS + pad

                def depth(px, pz):
                    """(px, pz) に立ったときの、めり込みの深さ・いちばん深い壁・壁の上のいちばん近い点"""
                    t = np.clip(((px - ax) * tx + (pz - az) * tz) / L2, 0.0, 1.0)
                    qx, qz = ax + tx * t, az + tz * t
                    dist = np.hypot(px - qx, pz - qz)
                    d = (px - ax) * nx + (pz - az) * nz
                    inner = (t > 0.0) & (t < 1.0)
                    pen = np.where(inner, R - d, R - dist)
                    pen = np.where((dist < R) & (d > -R), pen, 0.0)
                    i = int(np.argmax(pen))
                    return float(pen[i]), i, bool(inner[i]), float(qx[i]), float(qz[i]), float(dist[i])

                worst = 0.0
                for it in range(6):
                    worst, i, inner, qx, qz, dist = depth(x, z)
                    if worst <= 1e-5 or it == 5:
                        break
                    if inner or dist < 1e-6:
                        x += float(nx[i]) * worst
                        z += float(nz[i]) * worst
                    else:
                        x += (x - qx) / dist * worst
                        z += (z - qz) / dist * worst
                if worst > 0.03:
                    # 狭いすき間などで押し戻しきれないときは、動かない（壁を通り抜けないように）。
                    # ただし、はじめからめり込んでいるとき（物の上に降りた直後など）は、いまより深くならない動きなら通す（抜け出せるように）
                    pen0, i0 = depth(x0, z0)[:2]
                    if pen0 > 0.03 and depth(x1, z1)[0] <= pen0 + 1e-5:
                        x, z = float(x1), float(z1)
                    elif not (pen0 > 0.03 and worst <= pen0 + 1e-5):
                        x, z = float(x0), float(z0)
                        if pen0 > 0.03:
                            # いちばん深くめり込んでいる壁に沿う向きにだけ進む（2 枚の壁にはさまれた細いすき間を、歩いて抜けられるように）
                            ux, uz = float(tx[i0]), float(tz[i0])
                            ul = math.hypot(ux, uz)
                            if ul > 1e-6:
                                s = ((x1 - x0) * ux + (z1 - z0) * uz) / (ul * ul)
                                sx, sz = x0 + ux * s, z0 + uz * s
                                if depth(sx, sz)[0] <= pen0 + 1e-5:
                                    x, z = float(sx), float(sz)
        if self.water_block and not raised and self.mat is not None and self.is_water(x, z) and not self.is_water(x0, z0):
            if not self.is_water(x, z0):
                z = z0
            elif not self.is_water(x0, z):
                x = x0
            else:
                x, z = x0, z0
        return x, z

    def blocked(self, x, z, feet):
        """(x, z) に立つと何かにめり込むか（検査用）"""
        cand = self._candidates(x, z, feet)
        if cand is None:
            return False
        W, one, pad = cand
        ax, az, bx, bz, nx, nz = (W[:, i] for i in range(6))
        tx, tz = bx - ax, bz - az
        t = np.clip(((x - ax) * tx + (z - az) * tz) / np.maximum(tx * tx + tz * tz, 1e-9), 0.0, 1.0)
        front = ~one | ((x - ax) * nx + (z - az) * nz > -0.05)         # 建物の壁は表側にいるときだけ
        return bool((front & (np.hypot(x - ax - tx * t, z - az - tz * t) < RADIUS + pad - 0.04)).any())


CHUNK = 400_000       # 大きなメッシュは、この枚数の三角形ごとに小分けにして調べる
THIN = (5, 10, 11)    # 細かい飾りの多い物（木・看板・街灯と信号機）。高さ 10 cm 未満の面は当たりにしない


def mesh_parts(layer, pos, nor, col, idx, ground):
    """メッシュ 1 つ（の一部）から、壁と床を取り出す → (壁 (n, 8), 建物かどうか, 床 (m, 9) か None)"""
    tri = np.asarray(idx).reshape(-1, 3)
    if layer == 5 and col is not None:
        leaf = col[:, 1].astype(np.int32) * 100 > col[:, 0].astype(np.int32) * 106        # 葉には当たらない（幹と枝だけ）
        tri = tri[~leaf[tri].any(1)]
    if len(tri) == 0:
        return np.zeros((0, 8), "f4"), layer == 1, None
    W = _walls_of(pos, nor, tri, ground, 0.1 if layer in THIN else 0.04)
    F = None
    if layer in FLOOR_LAYERS:
        P = pos[tri]
        gn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        ar = np.linalg.norm(gn, axis=1)
        up = (np.abs(gn[:, 1]) > 0.5 * np.maximum(ar, 1e-9)) & (ar > 1e-5)
        if up.any():
            F = P[up].reshape(-1, 9).astype("f4")
    return W, layer == 1, F


def submit(pool, layer, pos, nor, col, idx, ground):
    """メッシュ 1 つの壁と床の取り出しを、並列の仕事として出す → 仕事のリスト（当たらない物は空）"""
    if layer not in SOLID_LAYERS or pos is None or len(pos) == 0:
        return []
    idx = np.asarray(idx).reshape(-1)
    return [pool.submit(mesh_parts, layer, pos, nor, col, idx[a:a + CHUNK * 3], ground) for a in range(0, len(idx), CHUNK * 3)]


def build_collision(meshes, heightfields, banks=None, mat=None, mat_b=None):
    """meshes = [{"layer", "name", "pos", "nor", "col", "idx"}, ...]（描画と同じ座標）→ Collision"""
    g = ground_fn(heightfields)
    parts = []
    for m in meshes:
        if m["layer"] not in SOLID_LAYERS or m.get("pos") is None or len(m["pos"]) == 0:
            continue
        idx = np.asarray(m["idx"]).reshape(-1)
        for a in range(0, len(idx), CHUNK * 3):                # 大きなメッシュは小分けに（メモリを使いすぎないように）
            parts.append(mesh_parts(m["layer"], m["pos"], m.get("nor"), m.get("col"), idx[a:a + CHUNK * 3], g))
    return assemble(parts, g, banks, mat, mat_b)


def assemble(parts, ground, banks=None, mat=None, mat_b=None):
    """mesh_parts の結果を集めて、マスに登録する → Collision"""
    C = Collision()
    g = ground
    C.ground = g
    walls = [W for W, _o, _f in parts if len(W)]
    ones = [np.full(len(W), o) for W, o, _f in parts if len(W)]
    floors = [F for _w, _o, F in parts if F is not None]
    if walls:
        W, one = _split(np.concatenate(walls), np.concatenate(ones))
        C.walls, C.one = W, one
        C.windex = _index(np.minimum(W[:, 0], W[:, 2]), np.minimum(W[:, 1], W[:, 3]), np.maximum(W[:, 0], W[:, 2]), np.maximum(W[:, 1], W[:, 3]))
    if floors:
        F = np.concatenate(floors)
        C.floors = F
        C.findex = _index(F[:, [0, 3, 6]].min(1), F[:, [2, 5, 8]].min(1), F[:, [0, 3, 6]].max(1), F[:, [2, 5, 8]].max(1))
    if banks is not None and len(banks.get("pos", ())):
        # 雪山: 断面 4 点 × 両端 2 つ = 8 頂点で 1 区間。尾根（断面の 3 点め）の線を当たりにする
        P = np.asarray(banks["pos"], "f4").reshape(-1, 2, 4, 3)
        H = np.asarray(banks["uv"], "f4").reshape(-1, 2, 4, 2)[:, :, 2, 0]
        B = np.column_stack([P[:, 0, 2, 0], P[:, 0, 2, 2], P[:, 1, 2, 0], P[:, 1, 2, 2], P[:, :, 2, 1].min(1), H.max(1)]).astype("f4")
        C.bank = B
        C.bindex = _index(np.minimum(B[:, 0], B[:, 2]) - BANK_PAD, np.minimum(B[:, 1], B[:, 3]) - BANK_PAD,
                          np.maximum(B[:, 0], B[:, 2]) + BANK_PAD, np.maximum(B[:, 1], B[:, 3]) + BANK_PAD)
    if mat is not None and mat_b is not None and (np.asarray(mat) == WATER_MAT).any():
        C.mat, C.mat_b = np.asarray(mat), tuple(float(v) for v in mat_b)
    C.stats = {"walls": int(len(C.walls)), "floors": int(len(C.floors)), "banks": int(len(C.bank)),
               "water": C.mat is not None}
    return C
