"""札幌の近景用の枝と葉。元の街路樹ごとに幹の位置・外形・葉色・天空光を受け取る。

葉の下絵も枝の節も数式から作る。反射像と影でも同じ立体を使うので、
視点を動かしたときに小枝がカメラの方を向いたり、表裏が切り替わったりしない。
"""
from __future__ import annotations

import math
from functools import lru_cache

import moderngl
import numpy as np

import shadow_detail
import sky_shaders
import night_lights
import seasons


def crowns(d):
    """models.tree の頂点列に一致する場合だけ近景を作る。他の樹木は地図のまま描く。"""
    pos, col = d["pos"], d["col"]
    if col is None or not len(pos):
        return
    leaf = col[:, 1] > col[:, 0] * np.float32(1.06)
    spans = np.flatnonzero(np.diff(leaf, prepend=False, append=False)).reshape(-1, 2)
    if not len(spans):
        return
    length = spans[:, 1] - spans[:, 0]
    starts = np.r_[0, spans[:-1, 1]]
    stems = spans[:, 0] - starts
    small = (length == 48) & (stems == 20)
    medium = ((length == 102) | (length == 114)) & (stems == 66)
    big = ((length == 126) | (length == 138)) & (stems == 125)
    pine = np.isin(length, [200, 244, 288]) & (stems == 15)
    if not (small | medium | big | pine).all():
        return
    idx = spans.ravel()
    if idx[-1] == len(col):
        idx = idx[:-1]
    lo = np.minimum.reduceat(pos, idx, axis=0)[::2]
    hi = np.maximum.reduceat(pos, idx, axis=0)[::2]
    radii = (hi - lo) * .5
    if np.any(radii < .1) or np.any(radii > 18):
        return
    mid = (hi + lo) * .5
    # 幹の上端とその下の輪の中心を結ぶ線上から新しい枝を出す。
    anchor = np.empty_like(mid)
    for mask, sides, ring in ((small,5,3), (medium,6,4), (big,7,4), (pine,5,2)):
        if mask.any():
            ids = starts[mask, None] + ring * sides + np.arange(sides)[None, :]
            top = pos[ids].mean(axis=1)
            neck = pos[ids - sides].mean(axis=1)
            anchor[mask] = top * .33 + neck * .67
    seed = np.mod(mid[:, 0] * 1.671 + mid[:, 2] * .438, math.tau)
    leaf_rgb = np.maximum.reduceat(col[:, :3], idx, axis=0)[::2] / 255.
    skylight = np.ones(len(leaf_rgb), "f4") * .85
    if d["slit"] is not None:
        sky = d["slit"][:, 3]
        avg = np.add.reduceat(sky, idx, dtype="f4")[::2] / length
        skylight = (.45 * avg + .55 * np.maximum.reduceat(sky, idx)[::2]) / 255.
    return np.ascontiguousarray(np.c_[mid, seed, radii, pine, leaf_rgb, skylight, anchor - mid,
                                      col[starts, 0] / 255.], "f4")


@lru_cache(maxsize=1)
def leaf_arrays(side=256):
    """RGBA の 2D 配列。R に濃淡、GB に葉の傾き、A に葉・葉柄の輪郭を記録する。"""
    rng = np.random.default_rng(4471)
    layers = np.zeros((14, side, side, 4), "u1")

    def blade(tile, a, b, w, val, tilt, vein=True):
        ax, ay = a
        bx, by = b
        u, v = bx - ax, by - ay
        rr = u*u + v*v
        if rr < 1.e-7:
            return
        x0 = max(0, int((min(ax, bx) - w) * side))
        y0 = max(0, int((min(ay, by) - w) * side))
        x1 = min(side, int((max(ax, bx) + w) * side + 1))
        y1 = min(side, int((max(ay, by) + w) * side + 1))
        if x1 <= x0 or y1 <= y0:
            return
        y = (np.arange(y0, y1, dtype="f4")[:, None] + .5) / side - ay
        x = (np.arange(x0, x1, dtype="f4")[None, :] + .5) / side - ax
        h = (x * u + y * v) / rr
        z = (x * v - y * u) / (w * math.sqrt(rr))
        inside = (h >= -.01) & (h < 1.)
        if vein:
            f = np.clip(h, 0., 1.)
            z += tilt * f * (1.-f)
            margin = np.abs(np.sin(math.pi * f)) ** .66
            rib = np.sin(2 * math.pi * (h * 8 - .96 * np.abs(z)))
            margin *= 1.07 - .24 * f + .04 * rib
            inside &= np.abs(z) < margin
            lum = val * (.92 + .18 * h + .066 * np.sign(z)) + 30 * (np.abs(z) < .071)
            lum += 9 * np.maximum(rib, 0.) ** 4
            bend = np.sign(z) * 34. + z * 20. + tilt * 70.
            nx = 128. + (v * bend + u * 39 * (h-.5)) / math.sqrt(rr)
            ny = 128. + (-u * bend + v * 39 * (h-.5)) / math.sqrt(rr)
        else:
            inside &= np.abs(z) < 1.0 - h * .43
            lum = np.full_like(h, val)
            nx, ny = np.full_like(h, 112 + tilt * 84), np.full_like(h, 154)
        part = tile[y0:y1, x0:x1]
        for i, channel in enumerate((lum, nx, ny)):
            part[:, :, i][inside] = np.clip(channel[inside], 1, 255).astype("u1")
        part[:, :, 3][inside] = 255

    for index, tile in enumerate(layers[:8]):
        pine = index >= 6
        phase = rng.uniform(0, math.tau)
        # 中央の小枝と、互生する細い小枝。先端ほど葉が小さい。
        tip = rng.uniform(.40, .60)
        blade(tile, (.5, 0.), (tip, .88), .009, 19, 0., False)
        count = 12 if pine else 8 + index % 3
        for j in range(count):
            f = (j + .5) / count
            s = (j % 2) * 2 - 1
            a = np.array([.5*(1-f) + tip*f, f * .80])
            q = s * (.35 + .038 * math.sin(j + phase)) * (1.-f**2)
            b = np.array([q, .17 + .23*(1-f) + rng.uniform(-.08,.08)]) + a
            blade(tile, a, b, .0055, 28, 0., False)
            angle = math.atan2(q, b[1] - a[1])
            sections = 10 if pine else 4 + (index % 2)
            for m in range(sections + 1):
                t = m / sections
                stem = a + (b-a) * (.18+.82*t)
                spread = (.23 if pine else .68) * ((m % 2)*2 - 1)
                if m == sections:
                    spread = 0.
                alpha = angle + spread + rng.uniform(-.31,.31)
                le = rng.uniform(.095,.19) * (1.-f*.31)
                width = le * (.111 if pine else rng.uniform(.22,.40))
                end = stem + le * np.array([math.sin(alpha), math.cos(alpha)])
                blade(tile, stem, end, width, rng.uniform(99, 201), rng.uniform(-.94,.94), not pine)
    # 春だけ使う 6 種の花房。通常の葉のアトラスは変えず、小枝の輪郭だけを引き継ぐ。
    # 五弁の切れ込みと脈、中心から縁へ開く花弁の傾斜。影にも同じ輪郭を使う。
    for j, tile in enumerate(layers[8:]):
        original = layers[j]
        twigs = (original[...,3] > 0) & (original[...,0] < 36)
        tile[twigs] = original[twigs]
        yx = np.argwhere(original[...,0]>96)
        for y0,x0 in yx[rng.choice(len(yx),size=68)]:
            size = rng.uniform(.038,.084)*side
            half = math.ceil(size)
            y0, x0 = int(y0), int(x0)
            ix = slice(max(0,x0-half),min(side,x0+half+1))
            iy = slice(max(0,y0-half),min(side,y0+half+1))
            y = (np.arange(iy.start,iy.stop,dtype="f4")[:,None]-y0)/size
            x = (np.arange(ix.start,ix.stop,dtype="f4")[None,:]-x0)/size
            a = np.arctan2(y,x)+rng.uniform(0,math.tau)
            r = np.hypot(x,y)
            lobe = np.maximum(.0,.5+.5*np.cos(5.*a))
            margin = .417+.587*lobe**.28-.147*lobe**19
            valid = r < margin
            light = 101+94*r+12*lobe+8*np.cos(25.*a)+rng.uniform(-21,15)
            light += 56*((r<.28) & (np.cos(12.*a)>.5))
            piece = tile[iy,ix]
            for channel,v in enumerate((light,128.+74*x,128.+74*y)):
                piece[...,channel][valid] = np.clip(np.broadcast_to(v,r.shape)[valid],1,255).astype("u1")
            piece[...,3][valid] = 255
    return layers


def _unit(pt):
    return pt / max(np.linalg.norm(pt), 1.e-8)


@lru_cache(maxsize=2)
def template(pine):
    """四角形の葉群、先細りの枝。遠景では配列の先頭にある大枝と葉群だけを使う。"""
    rng = np.random.default_rng(631 if pine else 583)
    up = np.array([0., 1., 0.])
    root = np.array([0., -.40, 0.])
    verts = []
    groups = [[], [], [], []]

    def quad(g, points, normal, material, bind, tint, grow):
        base = len(verts)
        basept = (points[0]+points[1])*.5
        for pt, n, uv, weight in zip(points, normal, ((0.,0.), (1.,0.), (1.,1.), (0.,1.)), bind):
            verts.append((*pt, weight, *n, tint, *uv, material, grow, *basept))
        groups[g] += [base,base+1,base+2,base,base+2,base+3]

    def limb(a, b, ra, rb, arm=False, finer=False):
        tangent = _unit(b-a)
        x = _unit(np.cross(tangent,[.22,.08,1.]))
        y = np.cross(tangent,x)
        sides = 3 if finer else 5
        ns = [math.cos(i*math.tau/sides)*x + math.sin(i*math.tau/sides)*y for i in range(sides)]
        for i, n in enumerate(ns):
            m = ns[i-1]
            quad(2 if finer else 1, [a+m*ra,a+n*ra,b+n*rb,b+m*rb], [m,n,n,m],
                 -1., (arm,arm,0.,0.), 1., 0.)

    def spray(a, axis, span, length, g):
        axis = _unit(axis)
        side = _unit(np.cross(axis, rng.normal(size=3)))
        n = _unit(np.cross(side,axis))
        if n[1] < 0:
            n = -n
        b = a + axis * length
        half = side * span * .5
        fold = n * span * rng.uniform(-.09,.09)
        pts = [a-half,a+half,b+half+fold,b-half-fold]
        norms = [n-side*.38, n+side*.38, n+side*.33+axis*.33, n-side*.33+axis*.33]
        layer = rng.integers(6,8) if pine else rng.integers(6)
        quad(g,pts,norms,layer,[0.]*4,rng.uniform(.83,1.19), float(g == 0))

    if not pine:
        # 主枝から左右に分かれる小枝。分岐は視点と独立した固定の三次元形状。
        for k in range(16):
            h = .94 - 1.52 * ((k+.55)/16) + rng.uniform(-.12,.12)
            a = k*2.399963 + rng.uniform(-.28,.28)
            out = np.array([math.cos(a),0.,math.sin(a)])
            cross = np.cross(out,up)
            axis = _unit(out * math.sqrt(max(0.,1.-h*h)) + up*h)
            end = axis * rng.uniform(.53,.77)
            bend = root*.55 + end*.45 + rng.normal(size=3)*.056
            limb(root,bend,.028,.014,True)
            limb(bend,end,.015,.008)
            for j in range(4):
                phi = 1.57*j + rng.uniform(-.43,.43)
                side = cross*math.cos(phi) + np.cross(axis,cross)*math.sin(phi)
                attach = end if j == 0 else bend + (end-bend)*rng.uniform(.48,.97)
                tip = end + axis*rng.uniform(.0,.20) + side*rng.uniform(.115,.295)
                mid = (attach+tip)*.5 + rng.normal(size=3)*.042
                limb(attach,mid,.010,.006,finer=True)
                limb(mid,tip,.006,.003,finer=True)
                for l in range(8):
                    vec = axis*.44 + side*.32 + rng.normal(size=3)*.57 + up*.12
                    base = mid + (tip-mid)*rng.uniform(.04,1.07)
                    size = rng.uniform(.29,.45)
                    spray(base,vec,size*rng.uniform(.67,.92),size,0 if l < 3 else 3)
    else:
        # 常緑針葉樹は幹のまわりに段状の枝を置き、下段ほど長く、先を垂らす。
        top = up * .94
        limb(root,top,.047,.008,True)
        for k in range(13):
            f = k / 13
            y = -.74 + f*1.76
            inner = up*y
            for j in range(8 if k < 10 else 5):
                a = k*1.74 + (j+rng.uniform(-.24,.24))*math.tau/(8 if k < 10 else 5)
                r = np.array([math.cos(a),0.,math.sin(a)])
                cross = np.cross(r,up)
                le = (.86-.78*f) * rng.uniform(.83,1.17)
                outer = inner + r*le - up*le*.16
                limb(inner,outer,.020-.014*f,.004)
                for l in range(8):
                    center = inner + (outer-inner)*(.14+.78*((l*5)%8)/8)
                    axis = r + cross*((l%2)*2-1)*.81 - up*rng.uniform(.23,1.1)
                    width = rng.uniform(.29,.48) * (1.-f*.58)
                    spray(center,axis,width,width*1.17,0 if l < 4 else 3)
    sizes = np.cumsum([len(g) for g in groups])
    return np.asarray(verts,"f4"), np.concatenate(groups).astype("u2"), tuple(int(n) for n in sizes)


_VERTEX = """#version 330 core
in vec3 aRoot;
in vec4 aPos, aNormal, aUv, iCenter, iRadius, iLeaf, iAnchor;
uniform mat4 uVP;
uniform vec3 uCam;
uniform float uTime, uWind, uEnd, uBlooming;
out vec3 vPos, vN, vUv, vOuter;
out vec4 vColor; out vec2 vTree;

void main() {
    float pine = iRadius.w;
    float seed = iCenter.w;
    mat2 turn = mat2(cos(seed),sin(seed),-sin(seed),cos(seed));
    vec3 local = aPos.xyz;
    float d = distance(uCam, iCenter.xyz);
    float lod = smoothstep(.16, .28, d/uEnd);
    bool lamina = aUv.z >= .0;
    if (lamina) {
        // 遠方へは大きな葉群だけを残す。距離境界で葉群の面積が変わらないようにする。
        float f = mix(-.97 * lod, .52 * lod, aUv.w);
        local += (local-aRoot)*f;
    }
    vec3 n = aNormal.xyz;
    local.xz = turn*local.xz;
    n.xz = turn*n.xz;
    float s = length(local.xz);
    local.y += s * (.092 * sin(dot(local.xz,vec2(4.1,3.3))+seed) + .096*cos(seed));
    local.xz *= 1.0 + .102 * sin(seed + dot(local,vec3(2.36,1.72,.6)));
    vec3 rad = iRadius.xyz;
    vec3 p = iCenter.xyz + local * rad;
    if (aPos.w > .5) p += iAnchor.xyz + vec3(0.,.40 * rad.y,0.);
    if (uWind > .0) {
        float w = clamp(.35*(local.y+1.) + s*.35, .0, 1.) * uWind;
        float ph = dot(p.xz,vec2(.071,.053));
        float g = sin(uTime*1.1+ph)*.55 + sin(uTime*2.3+ph*1.9+1.3)*.28 + sin(uTime*.37+ph*.3)*.5+.25;
        p.xz += vec2(.8,.6)*g*w*.15;
        p += vec3(sin(uTime*5.3+p.y*2.9+p.x*3.7), sin(uTime*4.1+p.x*3.1+p.z*2.3)*.6,
                  sin(uTime*4.7+p.z*3.3+p.y*2.1))*.014*w;
        if (lamina) p.y += sin(uTime*6.1 + p.y*3.7 + p.z*2.9)*.021*w*aUv.y;
    }
    vPos = p;
    vOuter = mix(local,vec3(local.x,.4+.3*local.y,local.z),pine);
    vN = normalize(n / rad);
    vColor = vec4(iLeaf.rgb*aNormal.w,iLeaf.w);
    vTree = vec2(pine,iAnchor.w);
    vUv = aUv.xyz;
    if (lamina && pine < .5 && iLeaf.r > .739*iLeaf.g && iLeaf.b < .49*iLeaf.g
            && uBlooming > .12+.76*fract(aNormal.w*7.72)) vUv.z += 8.;
    gl_Position = uVP * vec4(p,1.);
}
"""

_CUTOUT = """
uniform sampler2DArray uLeaves;
uniform float uWinter;
in vec3 vPos, vN, vUv, vOuter; in vec4 vColor; in vec2 vTree;
vec4 specimen() {
    if (vUv.z < .0) return vec4(.095,.5,.5,1.);
    vec4 tx = texture(uLeaves,vUv, -.24);
    float opacity = (1. - smoothstep(.1,1.,uWinter)*(1.-vTree.x));
    if (tx.a * opacity < .405) discard;
    return tx / max(.005,tx.a);
}
"""

_FRAGMENT = """#version 330 core
uniform mat4 uLightVP;
uniform sampler2DShadow uShadow;
uniform sampler2D uLightMap;
uniform vec3 uCam, uSunDir, uSunCol, uAmb, uHorizon;
uniform vec4 uLightB, uClip, uRange;
uniform float uFog, uEnd, uNight, uOvercast, uShadowBias, uGrade, uWet, uCover;
uniform bool uShadowOn;
layout(location = 0) out vec4 color;
layout(location = 1) out vec4 normal;
""" + sky_shaders.LOOKUP + shadow_detail.NEAR + night_lights.LIGHTING + seasons.LEAVES + _CUTOUT + """
void main() {
    float dist = distance(uCam,vPos);
    if (dist >= uEnd || (uRange.w > 0. && distance(uRange.xyz,vPos)>uRange.w)) discard;
    if (uClip.y > .5 && dot(uClip,vec4(vPos,1.)) < .018) discard;
    vec4 tx = specimen();
    float coverage = smoothstep(uEnd*.80,uEnd,dist);
    float dissolve = fract(dot(floor(vPos*20.),vec3(.75487,.56984,.87654)));
    if (coverage > dissolve) discard;
    vec3 view = (uCam-vPos)/max(.0001,dist);
    vec3 exterior = normalize(vOuter + vec3(0.,.0001,0.));
    vec3 n = normalize(vN);
    bool bark = tx.r < .146;
    vec3 pigment = vColor.rgb;
    if (vTree.x < .5) pigment = seasonTint(pigment, tx.r-.56+vOuter.y*.54);
    vec3 leaf = pigment * vec3(1.01,1.066,1.05) * (.30 + 1.19*tx.r);
    if (vUv.z > 7.5) leaf *= mix(vec3(.998,.688,.703),vec3(1.26,1.27,1.26),smoothstep(.28,.79,tx.r));
    leaf = mix(leaf,vec3(dot(leaf,vec3(.24,.58,.18))),.116+.08*vTree.x);
    float rough = .0;
    if (bark) {
        leaf = mix(vec3(.26,.184,.125),vec3(.512,.481,.425),smoothstep(.37,.69,vTree.y));
        leaf *= .92 + .16*dissolve;
    } else {
        if (n.y < .0) n = -n;
        vec3 m = normalize(n + vec3(tx.g-.5,.0,tx.b-.5)*1.16);
        n = normalize(m*.70 + exterior*.53);
        leaf *= mix(vec3(.70,.80,.90),vec3(1.09,1.054,.92),clamp(.44+vOuter.y*.64,.0,1.));
        rough = 1.;
    }
    float crown = clamp((.44 + .50*exterior.y)*.70 + .36*length(vOuter), .03,1.);
    vec3 ambient = uAmb*uAmb * (.43+.79*vColor.a) * (.51+.68*crown);
    float nl = dot(n,uSunDir);
    float back = pow(max(dot(-view,uSunDir),.0),3.);
    float sh = 1.;
    if (uShadowOn) {
        vec3 uvz = (uLightVP*vec4(vPos + exterior*.14,1.)).xyz * .5 + .5;
        vec2 border = min(uvz.xy,1.-uvz.xy);
        sh = texture(uShadow,vec3(uvz.xy,uvz.z-uShadowBias*.65));
        sh = mix(1., sh, smoothstep(.0,.04,min(border.x,border.y)));
        sh = visibility(vPos,exterior,sh,false);
    }
    vec3 beam = uSunDir*max(700.,1610.-vPos.y)/max(.045,uSunDir.y);
    float light = dome(normalize(beam+vPos-uCam)).a;
    sh *= mix(light,.48+.52*light,smoothstep(.016,.146,uSunDir.y));
    sh = mix(sh,.48,uOvercast*.88);
    float rim = .0;
    vec3 transmit = vec3(0.);
    if (!bark) {
        float layer = smoothstep(-.92,.7,dot(exterior,uSunDir));
        float brightness = mix(.12,.67,layer);
        nl = max(.0,nl)*.58 + brightness*.79;
        transmit = vec3(1.08,1.08,.28)*uSunCol*(.08+back*1.4)*sh*(1.-uOvercast);
        rim = pow(max(dot(normalize(uSunDir+view),n),.0),28.) * .10 * sh;
    }
    float snow = smoothstep(.15,.82,uCover)*smoothstep(.10,.76,n.y+.18*(tx.r-.5));
    leaf = mix(leaf, vec3(.85,.896,.95),snow);
    vec3 day = leaf*sqrt(max(vec3(.0),ambient + uSunCol*uSunCol*sh*max(.0,nl)+transmit)) + uSunCol*rim;
    vec3 col = day * uGrade * (1. - rough*uWet*.21);
    if (uNight > .0) {
        vec2 uv = vec2(vPos.x-uLightB.x, uLightB.w+vPos.z)/(uLightB.zw-uLightB.xy);
        vec3 lamp = textureLod(uLightMap,uv,1.).rgb;
        vec3 area = textureLod(uLightMap,uv,4.).rgb;
        vec3 moon = vec3(.10,.158,.27)*(.45+.65*crown)*(.5+.5*vColor.a);
        vec3 lx = lamp*lamp*(.68-.51*crown) + vec3(.042,.026,.02) + area*area*.57;
        vec3 energy, glint;
        localLights(vPos,n,normalize(uCam-vPos),dist,.7,.0,.0,.90,energy,glint);
        col = mix(col,leaf*sqrt((moon+lx)*(moon+lx)+energy*.82),uNight);
    }
    float mist = 1.-exp(-dist*dist*uFog*uFog - .00019*dist);
    color = vec4(mix(col,uHorizon,mist*(1.-uNight*.55)),0.);
    normal = vec4(0.);
}
"""

_DEPTH = """#version 330 core
layout(location=0) out vec4 result;
""" + _CUTOUT + """
void main() {
    result = specimen();
}
"""


def _frustum(vp, arr):
    center, rad = arr[:, :3], arr[:, 4:7]
    planes = np.vstack((vp[3] + vp[:3],vp[3] - vp[:3])).astype("f4")
    norm = np.linalg.norm(planes[:, :3], axis=1)
    a = np.einsum("ij,kj->ik",center,planes[:, :3]) + planes[:, 3]
    return (a >= -(rad.max(axis=1)[:,None]*1.68)*norm).all(axis=1)


class Foliage:
    def __init__(self, ctx, items):
        self.p = ctx.program(vertex_shader=_VERTEX, fragment_shader=_FRAGMENT)
        self.depth = ctx.program(vertex_shader=_VERTEX, fragment_shader=_DEPTH)
        layers = leaf_arrays()
        self.atlas = ctx.texture_array((layers.shape[2],layers.shape[1],len(layers)),4,layers)
        self.atlas.build_mipmaps()
        self.atlas.repeat_x = self.atlas.repeat_y = False
        self.atlas.filter = moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR
        self.atlas.anisotropy = min(4., ctx.max_anisotropy)
        self.models = []
        self.buffers = []
        for pine in (False,True):
            vertices, indices, sizes = template(pine)
            vbo, ibo = ctx.buffer(vertices), ctx.buffer(indices)
            arr = np.ascontiguousarray(items[items[:,7] == float(pine)])
            positions = np.ascontiguousarray(arr[:,:3].T)
            inst = ctx.buffer(reserve=max(arr.nbytes,64),dynamic=True)
            content = [(vbo,"4f 4f 4f 3f","aPos","aNormal","aUv","aRoot"),
                       (inst,"4f 4f 4f 4f /i","iCenter","iRadius","iLeaf","iAnchor")]
            vao = ctx.vertex_array(self.p,content,index_buffer=ibo,index_element_size=2)
            shadow = ctx.vertex_array(self.depth,content,index_buffer=ibo,index_element_size=2,skip_errors=True)
            self.buffers.extend((inst,ibo,vbo,vao,shadow))
            self.models.append((arr,positions,inst,vao,sizes,shadow))
        self.casters = {}

    def release(self):
        for obj in self.buffers[::-1]:
            obj.release()
        self.atlas.release()
        self.p.release()
        self.depth.release()

    def cast(self, renderer, vp, eye, tick, winter, force):
        """近いものは枝葉の実際の切り抜きで影を作る。葉を落とすと冬の枝の影になる。"""
        p = self.depth
        p["uVP"].write(np.ascontiguousarray(vp.T,"f4").tobytes())
        p["uCam"].value = tuple(eye)
        p["uTime"].value = tick
        p["uWind"].value = float(renderer.sway)*(1.+.8*renderer.wx["rain"])
        p["uLeaves"].value = 0
        p["uWinter"].value = winter
        p["uBlooming"].value = seasons.calendar(renderer)[3]
        end = self.distance(renderer.quality)
        p["uEnd"].value = end
        self.atlas.use(location=0)
        for k, (arr, pos, inst, _, sizes, shadow) in enumerate(self.models):
            if force or k not in self.casters:
                self.casters[k] = arr[_frustum(vp, arr)]
            items = self.casters[k]
            if not len(items):
                continue
            d2 = items[:,:3] - eye
            near = np.einsum("ij,ij->i",d2,d2) < (.285*end)**2
            for mask, count in ((near,sizes[3]),(~near,sizes[2 if winter>.22 else 1])):
                if mask.any():
                    batch = items[mask]
                    inst.write(batch)
                    shadow.render(moderngl.TRIANGLES,vertices=count,instances=len(batch))

    @staticmethod
    def distance(quality):
        return (90.,142.,210.,275.,348.)[quality]

    def render(self, renderer, cam, sun, fog, wx, rng, tick, end, shadows):
        p = self.p
        p["uVP"].write(np.asarray(cam["vp"].T,"f4").tobytes())
        p["uLightVP"].write(np.asarray(renderer.light_vp.T,"f4").tobytes())
        self.atlas.use(location=0)
        renderer.atmosphere.bind(p)
        shadow_detail.bind(renderer.detail_shadow,p,shadows)
        p["uLeaves"].value = 0
        p["uShadow"].value = 1
        p["uShadowOn"].value = bool(shadows)
        p["uLightMap"].value = 2
        night_lights.bind(renderer,p,True)
        p["uLightB"].value = renderer.light_b
        p["uShadowBias"].value = float(renderer.shadow_bias)
        p["uTime"].value = tick
        p["uFog"].value = float(fog)
        p["uEnd"].value = end
        p["uWind"].value = float(renderer.sway) * (1.+.8*wx["rain"])
        season = seasons.calendar(renderer)
        p["uSeason"].value = season
        p["uBlooming"].value = season[3]
        p["uWinter"].value = season[2]
        p["uCover"].value = float(wx["cover"]) if renderer.snow_opts["trees"] else .0
        p["uOvercast"].value = float(wx["oc"])
        p["uWet"].value = float(wx["wet"])
        p["uGrade"].value = float(wx["grade"])
        p["uNight"].value = float(renderer.night_t)
        p["uCam"].value = tuple(cam["eye"])
        p["uSunDir"].value = tuple(sun["dir"])
        p["uSunCol"].value = tuple(sun["col"])
        p["uAmb"].value = tuple(sun["amb"])
        p["uHorizon"].value = tuple(sun["horizon"])
        p["uClip"].value = tuple(wx.get("clip", (0.,0.,0.,0.)))
        p["uRange"].value = (*rng[0],rng[1]) if rng else (0.,0.,0.,0.)
        for arr, pos, inst, vao, sizes, _ in self.models:
            x,y,z = np.asarray(cam["eye"],"f4")
            d2 = (pos[0]-x)**2 + (pos[1]-y)**2 + (pos[2]-z)**2
            ids = np.flatnonzero(d2 < (end+18.)**2)
            if not len(ids):
                continue
            ids = ids[_frustum(cam["vp"], arr[ids])]
            d = d2[ids]
            near = d < (.282*end)**2
            winter = season[2] > .22
            for mask, count in ((near,sizes[3]),(~near,sizes[2 if winter else 1])):
                if mask.any():
                    batch = arr[ids[mask]]
                    inst.write(batch)
                    vao.render(moderngl.TRIANGLES,vertices=count,instances=len(batch))
