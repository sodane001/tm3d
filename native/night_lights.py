"""札幌の夜間照明。地図の各灯の位置と色を使い、照らす範囲ごとに GPU から引く。

光源 1 件は 3 画素で位置・半径、光量・種類、方向・影の区画番号。街全体の
光点を毎画素で調べず、触れる区画だけに参照を置く。距離は地図と同じメートル。
"""
from __future__ import annotations

import math

import moderngl
import numpy as np


STEP = 12.
WIDTH = 2048
LIMIT = 16
STREET, PARK, SIGNAL, HEAD, TAIL, DECK, GIRDER, PIER, TOWER, JET, WALL = range(1, 12)


def _sources(glow, bridge):
    """灯具の種類を生成時の光点径から復元。車は左右の前照灯、左右の尾灯の順。"""
    groups = []
    if glow is not None:
        groups.append(glow)
    if bridge is not None:
        groups.append(bridge)
    if not groups:
        return np.empty((0, 12), 'f4')
    g = np.concatenate(groups)
    a = np.zeros((len(g), 12), 'f4')
    a[:, :3] = g[:, :3]
    a[:, 9] = a[:, 11] = -1.
    radius = np.rint(g[:, 6] * 100).astype('i4')

    def light(mask, kind, reach, energy, tint=(1., 1., 1.)):
        a[mask, 3] = reach
        a[mask, 4:7] = (g[mask, 3:6] * tint)**2 * energy
        a[mask, 7] = kind

    light(radius == 140, STREET, 24., 34., (1., .929, .867))
    light(radius == 110, PARK, 14., 6.8, (1., .915, .80))
    light(radius == 50, SIGNAL, 15., 1.9)
    light(radius == 55, HEAD, 24., 21.)
    light(radius == 40, TAIL, 6.4, .77)
    at = np.flatnonzero(radius[:-2] == 55)
    at = at[radius[at+2] == 40]
    if len(at):
        axis = a[at, :3] - a[at+2, :3]
        length = np.linalg.norm(axis, axis=1)
        good = (length > 2.2) & (length < 14.)
        axis, at = axis[good] / length[good, None], at[good]
        a[at, 8:11] = axis
        a[at+2, 8:11] = -axis
        a[at, 9] = -.064
        a[at+2, 9] = -.13
        a[at, :3] += axis * .11
        a[at+2, :3] -= axis * .09
    light((radius == 220) & (g[:, 3] > .95), TOWER, 16., 7.2)
    light((radius == 400) & (g[:, 3] > .95), TOWER, 19., 14.)
    light((radius >= 200) & (g[:, 3] < .9) & (g[:, 5] > .9), JET, 15., 8.2, (.45, .89, 1.))
    road = np.arange(len(g)) >= (len(glow) if glow is not None else 0)
    light((radius == 125) & ~road, PARK, 14., 6.8)
    light((radius == 125) & road, DECK, 19., 24.)
    light(radius == 69, GIRDER, 15., 5.1)
    light(radius == 78, PIER, 20., 11.)
    a[radius == 140, 1] -= .07
    return np.ascontiguousarray(a[(a[:, 3] > .0) & np.isfinite(a).all(axis=1)])


def _facades(features):
    """tools/sapporo.py と同じ街区の座標で、庇、列柱、八角塔の配光を決める。"""
    present = {f.get("name") for f in features.values()}
    lights = []
    a = math.radians(10.6)
    # 東、北、上 → GL
    basis = np.array([[math.cos(a), .0, -math.sin(a)], [-math.sin(a), .0, -math.cos(a)], [.0, 1., .0]])
    pivot = np.zeros(3)

    def spot(east, north, height, aim, reach, power, rgb):
        position = pivot + np.array([east, north, height]) @ basis
        direction = np.asarray(aim) @ basis
        direction /= np.linalg.norm(direction)
        color = np.square(rgb) * power
        lights.append((*position, reach, *color, WALL, *direction, -1.))

    amber = (1., .748, .485)
    cream = (1., .858, .675)
    if "札幌ステラプレイス センター" in present:
        for x in np.linspace(-57.2, -41.7, 5):
            spot(x, -28.91, 5.88, (.0, -.29, -1.), 17., 16.5, cream)
            spot(x, -27.0, 6.94, (.0, .47, 1.), 16., 16., (.66, .83, 1.))
        for x in (-57.8,-41.1):
            spot(x, -27.57, 23.87, (.0, .44, 1.), 17., 11., (.67,.79,1.))
        for start, end in ((-40.2,52.25), (70.75,92.7)):
            for x in np.linspace(start,end,1+round((end-start)/7.7)):
                spot(x, -27.14, 1.41, (.0, .22, 1.), 14., 13.3, cream)
                spot(x, -26.85, 10.1, (.0, -.49, -1.), 24., 17., amber)
                spot(x, -26.93, 23.63, (.0, .24, 1.), 15., 7.8, cream)
    if "アピアドーム" in present:
        for t in np.arange(10)*math.tau/10:
            x, y = math.cos(t), math.sin(t)
            spot(-32.02+6.05*x,-58.54+10.36*y,2.62, (x,y,-.49), 11., 1.69, (.54,.84,1.))
    if "北海道庁旧本庁舎" in present:
        pivot = np.array([-229., .0, 452.])
        for s in (-1.,1.):
            for y in (14.6,20.8,27.):
                spot(s*23.,s*y,1.95,(-s*.38,.0,1.),21.,63.,cream)
                spot(-s*23.,s*y,1.95,(s*.38,.0,1.),21.,63.,cream)
            spot(16.,s*9.,2.2,(-.3,.0,1.),20.,34.,amber)
            spot(23.5,s*4.6,2.9,(-.38,.0,1.),22.,64.,cream)
            for x in (-16.3,-5.,5.,16.4):
                spot(x,s*32.,1.9,(.0,-s*.28,1.),22.,56.,amber)
        for t in np.arange(8)*math.tau/8:
            x, y = math.cos(t), math.sin(t)
            spot(.94+7.85*x,-.04+7.85*y,22.,(-.52*x,-.52*y,1.),19.,37.,(.796,.936,1.))
    if "札幌市時計台" in present:
        pivot = np.array([219.345,.0,606.64])
        for s in (-1.,1.):
            for y in (5.7,10.1):
                spot(-7.,s*y,1.84,(.456,.0,1.),14.,10.,cream)
            spot(-4.8,s*3.13,13.1,(.48,-.544,1.),9.,6.4,cream)
            spot(.0,s*13.54,1.9,(.0,-s*.32,1.),15.,12.,cream)
    return np.asarray(lights, 'f4').reshape(-1,12)


def build(points):
    """各灯の照射球と交わる XZ 区画を登録。上下の範囲も記録し、高層階での検索を省く。"""
    if not len(points):
        return None
    centers = points[:, (0, 2)]
    radius = points[:, 3:4]
    lo = np.floor((centers - radius) / STEP).astype('i4')
    hi = np.floor((centers + radius) / STEP).astype('i4')
    origin = lo.min(axis=0)
    nx, nz = map(int, hi.max(axis=0).astype('i8') + 1 - origin)
    if not (0 < nx <= 2048 and 0 < nz <= 2048 and nx * nz <= 1_000_000):
        return None
    span = hi - lo + 1
    n = span[:, 0] * span[:, 1]
    total = int(n.sum())
    if not 0 < total <= 6_000_000:
        return None
    idx = np.repeat(np.arange(len(points), dtype='i4'), n)
    seq = np.arange(total, dtype='i4') - (n.cumsum(dtype='i4') - n)[idx]
    x = lo[idx, 0] + seq % span[idx, 0]
    z = lo[idx, 1] + seq // span[idx, 0]
    diff = (np.column_stack((x, z)).astype('f4') + .5) * STEP - centers[idx]
    d = np.maximum(np.abs(diff) - .5 * STEP, .0)
    keep = np.einsum('ij,ij->i', d, d) < points[idx, 3]**2
    cell = ((z - origin[1]) * nx + x - origin[0])[keep]
    order = cell.argsort(kind='stable')
    cell, idx = cell[order], idx[keep][order]
    first = np.flatnonzero(np.diff(cell, prepend=-1))
    active = cell[first]
    count = np.diff(first, append=len(idx))
    slots = (count + 3) // 4
    base = slots.cumsum() - slots + 3 * len(points)
    data = np.zeros((((int(slots.sum()) + len(points) * 3 + WIDTH - 1) // WIDTH) * WIDTH, 4), 'f4')
    data[:3 * len(points)] = points.reshape(-1, 4)
    data.ravel()[np.repeat(base * 4 - first, count) + np.arange(len(idx))] = idx
    cells = np.zeros((nz * nx, 4), 'f4')
    cells[active, 0] = base
    cells[active, 1] = count
    cells[active, 2] = np.minimum.reduceat(points[idx, 1] - points[idx, 3], first)
    cells[active, 3] = np.maximum.reduceat(points[idx, 1] + points[idx, 3], first)
    return cells.reshape(nz, nx, 4), data.reshape(-1, WIDTH, 4), (*map(float, origin * STEP), STEP)


class Lights:
    def __init__(self, renderer):
        self.points = np.concatenate((_sources(renderer.map.glow, renderer.map.bridge_lamps),
                                      _facades(renderer.map.features)))
        self.grid = (.0, .0, .0)
        self.cells = self.table = self.depth = self.fbo = None
        self.shadows = np.full(LIMIT, -1, 'i4')
        self.vp = np.zeros((LIMIT, 4, 4), 'f4')
        self.center = self.key = None
        self.tile = 0
        try:
            result = build(self.points)
            if result is None:
                return
            cells, data, self.grid = result
            self.cells = self._texture(renderer.ctx, cells)
            self.table = self._texture(renderer.ctx, data)
        except (moderngl.Error, MemoryError):
            self.release()

    @staticmethod
    def _texture(ctx, a):
        h, w, c = a.shape
        tex = ctx.texture((w, h), c, a, dtype='f4')
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        tex.repeat_x = tex.repeat_y = False
        return tex

    def release(self):
        for obj in (self.cells, self.table, self.fbo, self.depth):
            if obj is not None:
                obj.release()
        self.cells = self.table = self.depth = self.fbo = None
        self.grid = (.0, .0, .0)

    def _slot(self, index, slot):
        self.points[index, 11] = slot
        address = index * 3 + 2
        self.table.write(self.points[index, 8:12], viewport=(address % WIDTH, address // WIDTH, 1, 1))

    def update(self, r, eye, perspective, look_at):
        """歩行者に近い灯の深度だけを更新する。視線を回しても投影する影は同じ。"""
        if self.table is None or r.quality == 0 or not r.shadows_on:
            return
        ctx = r.ctx
        tile = (0, 192, 256, 384, 512)[r.quality]
        slots = (0, 8, 12, 16, 16)[r.quality]
        if tile != self.tile:
            self.tile = tile
            if self.fbo is not None:
                self.fbo.release()
                self.depth.release()
                self.fbo = self.depth = None
            try:
                self.depth = ctx.depth_texture((tile * 4, tile * 4))
                self.depth.repeat_x = self.depth.repeat_y = False
                self.depth.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self.depth.compare_func = '<='
                self.fbo = ctx.framebuffer(depth_attachment=self.depth)
            except (moderngl.Error, MemoryError):
                return
        if self.fbo is None:
            return
        eye = np.asarray(eye, float)
        key = (tile, r._winter_shadow, *(r.layer_visible.get(i, True) for i in (1, 5, 6, 9, 11)))
        force = key != self.key
        if not force and np.linalg.norm(self.center - eye) < 2.25:
            return
        self.center = eye.copy()
        self.key = key
        p = self.points
        mode = p[:, 7]
        d = p[:, :3] - eye
        d2 = np.einsum('ij,ij->i', d, d)
        valid = ((mode == STREET) | (mode == PARK) | (mode == DECK) | (mode == HEAD))
        if not r.layer_visible.get(9, True):
            valid &= mode != HEAD
        if not r.layer_visible.get(6, True):
            valid &= mode != DECK
        score = d2 * np.where(mode == HEAD, 2.75, 1.)
        # 少し動いたときに、隣り合う灯を交互に描き直さない。
        score[p[:, 11] >= .0] *= .82
        ids = np.flatnonzero(valid & (d2 < 65.**2))
        ids = ids[score[ids].argsort()[:slots]]
        wanted = set(map(int, ids))
        for i, current in enumerate(self.shadows):
            if current >= 0 and (force or current not in wanted):
                self._slot(current, -1)
                self.shadows[i] = -1
        incoming = [i for i in ids if p[i, 11] < 0]
        if not incoming:
            return
        self.fbo.use()
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE | moderngl.BLEND)
        ctx.polygon_offset = (1.1, 1.)
        for j, source in zip(np.flatnonzero(self.shadows < 0), incoming):
            a = p[source]
            forward = a[8:11].astype(float)
            head = a[7] == HEAD and abs(forward[1]) < .5
            up = [0., 1., 0.] if head else [0., 0., 1.]
            where = a[:3].astype(float)
            proj = perspective(math.radians(83. if head else 143.), 1., .29, float(a[3]))
            vp = proj @ look_at(where, where + forward, up)
            self.vp[j] = vp.T
            self._slot(source, j)
            self.shadows[j] = source
            rect = (int(j % 4) * tile, int(j // 4) * tile, tile, tile)
            ctx.viewport = rect
            self.fbo.clear(depth=1., viewport=rect)
            r.prog_depth['uLightVP'].write(self.vp[j])
            C = r.cells
            if C is None:
                continue
            delta = np.maximum(np.abs(C["center"] - where) - C["extent"], .0)
            near = np.einsum("ij,ij->i", delta, delta) <= (a[3] + .5)**2
            for i, runs in r._runs(C, near).items():
                m = r.meshes[i]
                layer = m['layer']
                if layer not in (1, 5, 6, 9) or not r.layer_visible.get(layer, True):
                    continue
                r.prog_depth['uTreeDepth'].value = 2 if (layer == 5 and r._winter_shadow) else 0
                for first, count in runs:
                    m['dvao'].render(moderngl.TRIANGLES, vertices=count, first=first)
        ctx.polygon_offset = (.0, .0)


def bind(r, program, on):
    """消灯時も葉の配列テクスチャ（0）・色・比較の sampler は別の単位にする。

    条件分岐で読まない sampler も OpenGL の検証対象。昼の初回から設定しておく。
    """
    lamps = r.lights if on and r.night_t > .0 and r.layer_visible.get(11, True) else None
    program['uLampDepth'].value = 15
    program['uLampCells'].value = 12
    program['uLampData'].value = 13
    if lamps is None or lamps.table is None:
        program['uLampMap'].value = (.0, .0, .0)
        return
    program['uLampMap'].value = lamps.grid
    lamps.cells.use(location=12)
    lamps.table.use(location=13)
    program['uLampLayers'].value = tuple(int(r.layer_visible.get(i, True)) for i in (9, 6, 1)) + (
        int(r.layer_visible.get(4, True) and not (r.wx['cover'] > .5 and r.snow_opts['ice'])),)
    shadows = bool(r.shadows_on and r.quality > 0 and lamps.fbo is not None)
    program['uLampShadows'].value = shadows
    if shadows:
        lamps.depth.use(location=15)
        program['uLampVP'].write(lamps.vp)


LIGHTING = """
uniform vec3 uLampMap;
uniform ivec4 uLampLayers;
uniform sampler2D uLampCells, uLampData;
uniform sampler2DShadow uLampDepth;
uniform bool uLampShadows;
uniform mat4 uLampVP[16];

vec4 lampData(int i) { return texelFetch(uLampData, ivec2(i % 2048, i / 2048), 0); }

float lampVisibility(int slot, vec3 p, vec3 n, float distanceM, float NoL) {
    if (slot < 0 || !uLampShadows || distanceM > 59.) return 1.;
    float scale = 1. / float(textureSize(uLampDepth,0).x);
    vec4 q = uLampVP[slot] * vec4(p + n * (.018 + .046 * (1. - NoL)), 1.);
    if (q.w < .31) return 1.;
    vec3 proj = q.xyz / q.w;
    float inside = 1. - smoothstep(.82, .97, max(abs(proj.x), abs(proj.y)));
    if (inside <= .0 || proj.z > 1.) return 1.;
    vec2 uv = (vec2(slot % 4, slot / 4) + .5) * .25 + .125 * proj.xy;
    float z = proj.z * .5 + .5 - (.00009 + .0027/q.w);
    vec2 t = vec2(.68,.33) * scale;
    float sh = textureLod(uLampDepth, vec3(uv+t,z),.0) + textureLod(uLampDepth, vec3(uv-t,z),.0);
    t = vec2(-t.y,t.x);
    sh += textureLod(uLampDepth, vec3(uv+t,z),.0) + textureLod(uLampDepth, vec3(uv-t,z),.0);
    return 1. - (1. - .25*sh) * inside * (1. - smoothstep(27.,59.,distanceM)) * .88;
}

// 逆二乗減衰と配光。灯具の大きさ・画素の広がりも鏡面ハイライトの幅に含める。
void localLights(vec3 p, vec3 n, vec3 v, float dist, float rough, float spec,
                 float px, float scatter, out vec3 energy, out vec3 glint) {
    energy = vec3(.0); glint = vec3(.0);
    if (uLampMap.z <= .0 || dist > 490.) return;
    ivec2 cell = ivec2(floor((p.xz - uLampMap.xy) / uLampMap.z));
    if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, textureSize(uLampCells,0)))) return;
    vec4 info = texelFetch(uLampCells,cell,0);
    if (p.y < info.z || p.y > info.w || info.y < .5) return;
    float nv = clamp(dot(n,v), .018, 1.);
    float r2 = rough * rough;
    ivec4 ids = ivec4(0);
    for (int j = 0; j < int(info.y); ++j) {
        if ((j & 3) == 0) ids = ivec4(lampData(int(info.x) + j / 4));
        int id = ids[j & 3] * 3;
        vec4 a = lampData(id);
        vec3 d = a.xyz - p;
        float d2 = max(.001, dot(d,d));
        float fall = d2 / (a.w * a.w);
        if (fall >= 1.) continue;
        vec4 b = lampData(id+1);
        int kind = int(b.w);
        if ((uLampLayers.x == 0 && (kind == 4 || kind == 5)) ||
            (uLampLayers.y == 0 && (kind >= 6 && kind <= 8)) ||
            (uLampLayers.z == 0 && (kind == 9 || kind == 11)) ||
            (uLampLayers.w == 0 && kind == 10)) continue;
        vec3 l = d * inversesqrt(d2);
        vec4 axis = lampData(id+2);
        float profile = 1.;
        float lampSize = .19;
        if (kind == 1 || kind == 6) {
            // 道路照明は下向き。橋面を透過した光が水に落ちないようにする。
            profile = smoothstep(.055,.64,l.y);
            if (kind == 6) profile *= 1. - smoothstep(5.97, 6.74, d.y);
            lampSize = .285;
        } else if (kind == 2) {
            profile = 1. - .95*smoothstep(.0,.75,-l.y);
        } else if (kind == 4 || kind == 5) {
            float cosA = dot(axis.xyz, -l);
            profile = kind == 4 ? smoothstep(.796,.976,cosA) * smoothstep(-.04,.045,l.y)
                                : smoothstep(-.16,.76,cosA);
            if (kind == 4) profile *= 1. - .86*smoothstep(.18,.68,l.y);
            lampSize = .109;
        } else if (kind == 7 || kind == 8) {
            profile = mix(.22,1.,smoothstep(-.26,.51,l.y));
            profile *= 1. - smoothstep(.18,.93,-d.y);
            lampSize = .252;
        } else if (kind == 10) {
            lampSize = .62;
        } else if (kind == 11) {
            profile = smoothstep(.57,.94,dot(axis.xyz,-l));
        }
        if (profile < .001) continue;
        float nl = clamp(dot(n,l), .0, 1.);
        float visibility = lampVisibility(int(axis.w),p,n,dist,nl);
        float attenuation = (1.-fall*fall);
        vec3 incident = b.rgb * (profile * visibility * attenuation * attenuation / (d2 + 1.12));
        float wrap = mix(nl,.44+.56*nl,scatter);
        if (kind == 3) wrap *= .27;
        energy += incident * wrap;
        if (spec > .001 && nl > .0) {
            vec3 h = (v+l)*inversesqrt(max(.0001, dot(v+l,v+l)));
            float nh = clamp(dot(n,h),.0,1.);
            float vh = clamp(dot(v,h),.0,1.);
            float width = lampSize*lampSize + min(.47, px*px*.125);
            float alpha2 = min(.55,r2*r2 + width*.36/(d2+.14));
            float a2 = max(.000032,alpha2);
            float den = 1. - nh*nh*(1.-a2);
            float D = .31831*a2 / (den*den);
            float vis = .5 / (nl*sqrt(nv*nv*(1.-a2)+a2) + nv*sqrt(nl*nl*(1.-a2)+a2));
            float fres = .041 + .959*pow(1.-vh,5.);
            float shine = spec*D*vis*nl*fres;
            if (kind == 3) shine *= 2.45;
            glint += incident * min(shine, 230.);
        }
    }
    float fade = 1.-smoothstep(194.,490.,dist);
    energy *= fade;
    glint *= fade;
}
"""
