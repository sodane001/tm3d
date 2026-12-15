"""札幌の水面。元の地形を残して描画・歩行に使う標高をそろえ、近くの鏡像用の面を求める。"""
import math

import moderngl
import numpy as np
import wavefield


def _components(mask):
    """標高格子上でつながった水域を抽出。ごく狭い水路は地形に沿ったままにする。"""
    padded = np.pad(mask, 1)
    w = padded.shape[1]
    flat = padded.ravel()
    adjacent = (-1, 1, -w, w, -w-1, -w+1, w-1, w+1)
    for first in np.flatnonzero(flat).tolist():
        if not flat[first]:
            continue
        flat[first] = False
        region = [first]
        for i in region:
            for d in adjacent:
                if flat[i+d]:
                    flat[i+d] = False
                    region.append(i+d)
        if len(region) >= 12:
            r, c = np.divmod(np.asarray(region), w)
            yield r-1, c-1


def river_levels(x, north, heights, banks=None):
    """豊平川。川を横切る方向のばらつきを取り、落差のある場所を含む連続的な縦断面にする。"""
    # 南西に行くほど上流。標高データの水域は両岸より 5 m 以上高く補間された地点もある。
    # 水域だけで決めず、河川敷の低い所と川の中の低い所を区間ごとに照合する。
    axis = np.array([-.4, math.sqrt(.84)])  # 描画の xz（東、南）
    s = x*axis[0] - north*axis[1]
    t = np.linspace(s.min(), s.max(), max(2, round(np.ptp(s)/27.)+1))
    def profile(coords, levels):
        sections = [levels[abs(coords-q) < 61.] for q in t]
        return np.array([np.percentile(part,15) if len(part) else np.inf for part in sections])

    centiles = profile(s,heights)
    if banks is not None:
        east, north, shore = banks
        centiles = np.minimum(centiles,profile(east*axis[0]-north*axis[1],shore))
    valid = np.isfinite(centiles)
    centiles = np.interp(t,t[valid],centiles[valid])
    weights = np.exp(-.5*((t[:, None]-t)/68.)**2)
    weights /= weights.sum(axis=1, keepdims=True)
    z = weights @ centiles
    # 逆流する勾配の両側へ誤差を振り分け、段差を残さない。
    rise = .0012*t
    z = (np.maximum.accumulate(z-rise) + np.minimum.accumulate((z-rise)[::-1])[::-1]) * .5 + rise
    z = weights @ z - .41
    slope = np.interp(s, t, np.gradient(z,t))
    return np.interp(s, t, z), slope*axis[0], slope*axis[1]


def _neighbours(r, c, shape, count):
    """指定された水域から count 格子内の点と、その最寄りの水面上の点。"""
    iy, ix = np.mgrid[-count:count+1, -count:count+1]
    dy, dx = iy.ravel(), ix.ravel()
    order = np.argsort(dy*dy+dx*dx,kind="stable")
    offset = np.column_stack((dy,dx))[order]
    # 短い辺から見る。同じ距離に複数点あるときは一番目で固定する。
    taken = np.zeros(shape,bool)
    taken[r,c] = True
    entries = []
    for dy,dx in offset[1:]:
        length = math.hypot(dy,dx)
        if length > count:
            break
        row = np.clip(r+dy,0,shape[0]-1)
        col = np.clip(c+dx,0,shape[1]-1)
        ids = np.flatnonzero(~taken[row,col])
        if len(ids):
            taken[row[ids],col[ids]] = True
            entries.append(np.column_stack((row[ids],col[ids],ids)))
    if entries:
        return np.vstack(entries).T
    return np.empty((3,0),np.intp)


def level_grid(bounds, heights, material, coverage, shore=None):
    """水面とすぐ隣の河岸をつなぐ。戻り値は表示用の標高、水域マスク、鏡像の点と法線。"""
    x0,y0,x1,y1 = bounds
    u0,v0,u1,v1 = coverage
    ny,nx = heights.shape
    xs = np.linspace(x0,x1,nx)
    ys = np.linspace(y0,y1,ny)
    iy = np.clip(((v1-ys)/(v1-v0)*material.shape[0]).astype(int),0,material.shape[0]-1)
    ix = np.clip(((xs-u0)/(u1-u0)*material.shape[1]).astype(int),0,material.shape[1]-1)
    mask = material[np.ix_(iy,ix)] == 15
    mask &= ((ys>=v0-.05) & (ys<=v1+.05))[:,None] & ((xs>=u0-.05) & (xs<=u1+.05))
    new = heights.copy()
    changed = np.zeros_like(mask)
    planes = []
    grid = (x1-x0)/(nx-1)
    for r,c in _components(mask):
        x, y, h = xs[c], ys[r], heights[r,c]
        span = max(np.ptp(x), np.ptp(y))
        if span > 650. and len(r)*grid*grid > 30000.:
            rr,cc,near = _neighbours(r,c,mask.shape,4)
            land = ~mask[rr,cc]
            rr,cc,near = rr[land],cc[land],near[land]
            z, sx, sz = river_levels(x,y,h,(xs[cc],ys[rr],heights[rr,cc]))
            # 水際の格子点が川底に飛び込むのを防ぎ、陸側 12 m で元の堤防に戻す。
            xz = np.column_stack((xs[cc],np.zeros(len(cc)),-ys[rr]))
            dx,dz = xs[cc]-x[near],y[near]-ys[rr]
            along = z[near] + sx[near]*dx + sz[near]*dz
            meters = np.maximum(0.,np.hypot(dx,dz)-.46*grid)
            if shore and min(shore[0]) > 1:
                precise = -shore_distance(shore,coverage,xz)
                meters = np.where(precise < 6.33,np.maximum(precise,0.),np.maximum(6.33,meters))
            k = np.clip((meters-.56)/11.44,.0,1.)
            k *= k*(3.-2.*k)
            delta = heights[rr,cc]-along
            ramp = np.minimum(.18*meters+.022,np.maximum(.065*meters,delta))
            new[rr,cc] = along + ramp + (delta-ramp)*k
        elif np.percentile(h,92)-np.percentile(h,8) <= 1.04 and span < 560.:
            z = np.full_like(x, np.percentile(h,24)-.102)
            sx = sz = np.zeros_like(x)
        else:
            continue
        new[r,c] = z
        changed[r,c] = True
        # 数 m おきに反射面の候補を残す。小さな池は端にも候補を持つ。
        step = 2 if span > 70. else 1
        at = (r%step==0) & (c%step==0)
        planes.append(np.column_stack((x, z, -y, -sx, np.ones_like(x), -sz, x*0.+grid*step, x*0.))[at])
    anchors = np.vstack(planes).astype("f4") if planes else np.empty((0,8),"f4")
    return new, changed, anchors


def level_terrain(positions, normals, heightfields, mat, coverage, shore=None):
    """元の標高格子と同じ順に並ぶ地形メッシュだけが対象。ファイルの標高は変更しない。"""
    if not heightfields or not mat or not coverage:
        return None
    bounds, heights = heightfields[0]
    size = heights.size
    if (size > len(positions) or min(heights.shape) < 2 or mat[1] != 1 or mat[2] is None
            or not np.allclose(positions[:size,1], heights.ravel(), rtol=0., atol=.001)):
        return None
    mw, mh = mat[0]
    material = np.frombuffer(mat[2], np.uint8).reshape(mh, mw)
    new, changed, anchors = level_grid(bounds, heights, material, coverage, shore)
    if len(anchors):
        positions[:size,1] = new.ravel()
        heightfields[0] = (bounds,new)
        if normals is not None:
            # 岸に接する 1 格子分の法線も更新して段差の陰影をつなぐ。
            r,c = np.where(new != heights)
            r = np.clip(r[:,None] + np.array([-1,1,0,0,0]),0,new.shape[0]-1)
            c = np.clip(c[:,None] + np.array([0,0,-1,1,0]),0,new.shape[1]-1)
            idx = np.unique(r * new.shape[1] + c)
            gy,gx = np.gradient(new, (bounds[3]-bounds[1])/(new.shape[0]-1), (bounds[2]-bounds[0])/(new.shape[1]-1))
            n = np.column_stack((-gx.ravel()[idx], np.ones(len(idx)), gy.ravel()[idx]))
            normals[idx] = n / np.linalg.norm(n, axis=1, keepdims=True)
    return anchors, changed, Banks(bounds, heights, new-heights)


class Banks:
    """川岸の高さを変えた分だけ、地面に立つもの・縁石・橋脚の下端も動かす。"""
    def __init__(self,bounds,heights,displacement):
        self.bounds = bounds
        self.heights = heights
        self.field = displacement
        iy,ix = np.where(np.abs(displacement) > .0005)
        h,w = displacement.shape
        self.blocks = np.zeros((h//8+2,w//8+2),bool)
        for r in (-1,1):
            for c in (-1,1):
                self.blocks[(iy+r)//8,(ix+c)//8] = True

    def delta(self, points, feet=False):
        result = np.zeros(len(points),"f4")
        x0,y0,x1,y1 = self.bounds
        h,w = self.field.shape
        u = (points[:,0]-x0)*np.float32((w-1)/(x1-x0))
        v = (-points[:,2]-y0)*np.float32((h-1)/(y1-y0))
        valid = (u>=.0)&(u<w-1)&(v>=.0)&(v<h-1)
        bi = np.clip((u*.125).astype("i4"),0,w//8)
        bj = np.clip((v*.125).astype("i4"),0,h//8)
        ids = np.flatnonzero(valid & self.blocks[bj,bi])
        if not len(ids):
            return result
        u,v = u[ids],v[ids]
        i,j = u.astype(int),v.astype(int)
        dx,dz = u-i,v-j

        def sample(tex):
            a = tex[j,i]*(1.-dx) + tex[j,i+1]*dx
            b = tex[j+1,i]*(1.-dx) + tex[j+1,i+1]*dx
            return a + (b-a)*dz

        disp = sample(self.field)
        if feet:
            disp *= points[ids,1]-sample(self.heights) < 1.48
        result[ids] = disp
        return result

    def move(self,mesh):
        pos,col,layer = mesh["pos"],mesh["col"],mesh["layer"]
        if not len(pos):
            return
        if layer == 5 and col is not None:
            # 葉と幹を別々に補間すると木が曲がるので、根元の移動量を木ごとに配る。
            leaf = col[:,1] > col[:,0]*np.float32(1.06)
            end = np.flatnonzero(leaf[:-1] & ~leaf[1:]) + 1
            start = np.r_[0,end]
            if len(start) < len(pos)//12:
                offset = self.delta(pos[start])
                for s,t,value in zip(start,np.r_[end,len(pos)],offset):
                    if abs(value) > .0005:
                        pos[s:t,1] += value
        elif mesh["name"] == "ベンチ" and not len(pos)%80:
            blocks = pos.reshape(-1,80,3)
            blocks[:,:,1] += self.delta(blocks.mean(axis=1))[:,None]
        elif mesh["name"] == "高架橋":
            pos[:,1] += self.delta(pos,True)
        elif layer in (2,3,8,9,11,12):
            for at in range(0,len(pos),262144):
                chunk = pos[at:at+262144]
                chunk[:,1] += self.delta(chunk)


def _split_triangle(n):
    """各辺を n 分割する重心座標と、元の巻き順にそろえた三角形の表。"""
    weights, triangles, index = [], [], {}
    for j in range(n+1):
        for i in range(n-j+1):
            index[i,j] = len(weights)
            weights.append(((n-i-j)/n, i/n, j/n))
    for j in range(n):
        for i in range(n-j):
            a,b,c = index[i,j],index[i+1,j],index[i,j+1]
            triangles.append((a,b,c))
            if i+j+1 < n:
                triangles.append((b,index[i+1,j+1],c))
    return np.asarray(weights,"f4"), np.asarray(triangles,"u4")


def shore_distance(data, coverage, points):
    """シェーダーと同じ線形補間で、水際までの距離を m に直す。"""
    (w,h), comp, buf, _ = data
    assert comp == 1
    field = np.frombuffer(buf,"u1").reshape(h,w)
    x0,y0,x1,y1 = coverage
    fx = np.clip((points[:,0]-x0)*w/(x1-x0)-.5, 0., w-1.001)
    fy = np.clip((points[:,2]+y1)*h/(y1-y0)-.5, 0., h-1.001)
    i, j = fx.astype(int), fy.astype(int)
    dx, dy = fx-i, fy-j
    a = field[j,i]*(1.-dx) + field[j,i+1]*dx
    b = field[j+1,i]*(1.-dx) + field[j+1,i+1]*dx
    return ((a + dy*(b-a) - 128.)*.05).astype("f4")


def refine_shore(mesh, changed, data, coverage, n=6):
    """汀線をまたぐ地形だけ細分化。水が岸の傾斜を登らず、陸側では元の三角形へ連続的に戻る。"""
    if data is None or data[1] != 1 or min(data[0]) < 2 or not changed.any():
        return
    tri = mesh["idx"].reshape(-1,3)
    pos = mesh["pos"]
    wet = np.zeros(len(pos),bool)
    wet[:changed.size] = changed.ravel()
    mask = wet[tri]
    split = mask.any(axis=1) & ~mask.all(axis=1) & (tri < changed.size).all(axis=1)
    count = split.sum()
    if not count or count > 48000:
        return
    source = tri[split]
    weights, pattern = _split_triangle(n)
    first = (np.arange(count,dtype="u4")*len(weights) + len(pos))[:,None,None]
    mesh["idx"] = np.vstack((tri[~split],(first+pattern).reshape(-1,3))).ravel()
    # 同じ辺の点は隣の三角形との間で同一の位置になる。材質、光、UV も同じ重みで補間する。
    vals = {}
    for key in ("pos","nor","col","uv","smat","slit","feat","feat_u"):
        a = mesh.get(key)
        if a is None:
            continue
        b = (weights @ a[source].reshape(count,3,-1).astype("f4")).reshape(-1,*a.shape[1:])
        vals[key] = np.rint(b).astype(a.dtype) if a.dtype.kind in "iu" else b
    p = vals["pos"]
    wet_w = weights[None,:,:] * mask[split,None,:]
    total = wet_w.sum(axis=2).ravel()
    level = (wet_w*pos[source,1][:,None,:]).sum(axis=2).ravel() / np.maximum(total,.001)
    distance = shore_distance(data, coverage, p)
    blend = np.clip((distance + 2.2)/2.1, .0, 1.)
    blend = blend*blend*(3.-2.*blend) * np.minimum(total*3.,1.)
    blend[total >= .999] = .0
    bank = np.clip(-distance,0.,2.) * .172
    p[:,1] += blend * (level + bank - p[:,1])
    if "nor" in vals:
        normals = vals["nor"]
        normals += (np.array([0.,1.,0.])-normals)*blend[:,None]
        normals /= np.maximum(.00001,np.linalg.norm(normals,axis=1,keepdims=True))
    for key, add in vals.items():
        mesh[key] = np.concatenate((mesh[key],add))


def basins(pos, colors):
    """噴水の円形水盤。扇状の三角形の中心を探して、噴流や白波は除く。"""
    if colors is None:
        return np.empty((0,8), "f4")
    ring = pos[colors[:,3] == 255]
    if len(ring) < 12 or len(ring)%3:
        return np.empty((0,8), "f4")
    centres, counts = np.unique(ring, axis=0, return_counts=True)
    out = []
    for point in centres[counts >= 8]:
        tris = ring.reshape(-1,3,3)
        spans = tris[np.any(np.all(tris==point, axis=2),axis=1)] - point
        radius = np.linalg.norm(spans[:,1], axis=1).max()
        if radius < .25 or radius > 48.:
            continue
        p = spans.reshape(-1,3)
        sx,sz = np.linalg.lstsq(p[:,[0,2]],p[:,1],rcond=None)[0]
        out.append((*point, -sx, 1., -sz, radius, 1.))
    return np.array(out,"f4").reshape(-1,8)


def select_plane(points, cam, ground, fountains, limit):
    """視野に入る一番近い水域で、鏡像を描く面を決定。遠くの水は地図へのレイで補う。"""
    if points is None or not len(points):
        return None
    eye = cam["eye"]
    v = points[:,:3] - eye
    dist2 = np.einsum("ij,ij->i", v, v)
    keep = (dist2 < limit*limit) & (v[:,1] < -.16)
    if not ground:
        keep &= points[:,7] == 1.
    if not fountains:
        keep &= points[:,7] == 0.
    if not keep.any():
        return None
    pts = points[keep]
    vp = cam["vp"]
    ndc = v[keep] @ vp[[0,1,3], :3].T
    edge = np.abs(ndc[:,:2]) - ndc[:,2:3]
    radius = pts[:,6:7]
    inside = ((ndc[:,2] > -pts[:,6]) &
              (edge < radius * np.linalg.norm(vp[:2,:3], axis=1)).all(axis=1))
    if not inside.any():
        return None
    projected = ndc[:,:2] / np.maximum(1., ndc[:,2:3])
    score = dist2[keep]*(1. + .23 * np.square(projected).sum(axis=1))
    idx = np.argmin(np.where(inside, score, np.inf))
    point = pts[idx]
    n = point[3:6].astype(float)
    n /= np.linalg.norm(n)
    plane = np.append(n,-n @ point[:3])
    if n @ eye + plane[3] <= .10:
        return None
    return plane


def reflected_camera(cam, plane, overscan):
    """法線が単位長の面でカメラを反転。波で少し画面の外まで見えるので画角も広げる。"""
    refl = np.eye(4)
    refl[:3,:] -= 2.*plane[:3,None]*plane[None,:]
    vp = cam["vp"] @ refl
    vp[:2] /= overscan
    return dict(cam, eye=refl[:3,:3] @ cam["eye"] + refl[:3,3], vp=vp, inv=np.linalg.inv(vp))





class Mirror:
    """カメラのそばに水面があるときだけ、空・橋・街路樹・窓の鏡像を描く。"""
    OVERSCAN = 1.21

    def __init__(self, ctx):
        self.ctx = ctx
        self.fbo = self.color = self.depth = self.plane = self.camera = None
        wave, self.height_scale = wavefield.spectrum()
        self.waves = ctx.texture3d(wave.shape[:3][::-1], 4, wave)
        self.waves.build_mipmaps()
        self.waves.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.piers = np.empty((12,4),"f4")

    def footings(self, p, eye, points):
        """橋脚の座標系を、同じ位置で生じる白波と後流の描画にも使う。"""
        delta = points[:,:2]-np.asarray(eye)[::2]
        dist = np.einsum("ij,ij->i",delta,delta)
        near = np.flatnonzero(dist<225.**2)
        if len(near):
            near = near[np.argsort(dist[near])[:len(self.piers)]]
            self.piers[:len(near)] = points[near]
            self.piers[len(near):] = .0
            p["uFootings"].write(self.piers)
        p["uFootingCount"].value = len(near)

    def _clear(self):
        if self.fbo is not None:
            self.fbo.release()
            self.depth.release()
            self.color.release()
            self.fbo = self.color = self.depth = None

    def begin(self, points, cam, size, quality, ground, fountains):
        self.plane = None
        if quality == 0:
            return False
        self.plane = select_plane(points, cam, ground, fountains, (0,80,156,210,300)[quality])
        if self.plane is None:
            return False
        self.camera = reflected_camera(cam,self.plane,self.OVERSCAN)
        scale = min((0., .48, .68, .83, 1.)[quality], 2560./max(1, max(size)))
        res = tuple(max(1, round(w*scale)) for w in size)
        if self.fbo is None or self.fbo.size != res:
            self._clear()
            self.color = self.ctx.texture(res,4,dtype="f2")
            self.depth = self.ctx.depth_texture(res)
            self.depth.compare_func = ""
            self.depth.filter = (moderngl.NEAREST,moderngl.NEAREST)
            self.color.repeat_x = self.color.repeat_y = False
            self.depth.repeat_x = self.depth.repeat_y = False
            self.fbo = self.ctx.framebuffer([self.color], self.depth)
        self.fbo.use()
        self.fbo.clear(depth=1.)
        return True

    def bind(self, p):
        p["uMirrorPlane"].value = (.0, .0, .0, .0) if self.plane is None else tuple(self.plane)
        if self.plane is None:
            return
        self.color.build_mipmaps(max_level=min(5, int(math.log2(max(self.color.size)))))
        self.color.use(location=12)
        self.depth.use(location=13)
        p["uMirror"].value = 12
        p["uMirrorDepth"].value = 13
        p["uMirrorVP"].write(np.ascontiguousarray(self.camera["vp"].T, dtype="f4"))

    def release(self):
        self._clear()
        self.waves.release()
