"""札幌の星空ガイド。恒星の番号は data/stars.tsv の等級順（先頭が 0）。

星表の同じベクトルを使うので、時刻や画角が変わってもラベルが発光点に追従する。
線は代表的な星の並びをたどる補助線で、星座の境界を表したものではない。
星名の参考 https://eco.mtk.nao.ac.jp/koyomi/faq/stars.html
"""
import moderngl
import numpy as np

import celestial
import sky_shaders


NAMES = {
    0: "シリウス", 2: "アークトゥルス", 4: "ベガ", 5: "カペラ", 6: "リゲル",
    7: "プロキオン", 9: "ベテルギウス", 11: "アルタイル", 13: "アルデバラン",
    15: "スピカ", 16: "アンタレス", 17: "ポルックス", 18: "フォーマルハウト",
    20: "デネブ", 22: "レグルス", 24: "カストル", 47: "北極星",
    55: "アルフェラッツ", 61: "アルゴル", 63: "デネボラ", 144: "すばる",
}
# 破線は季節の三角形と四辺形。実線は北斗七星、カシオペヤ座などの特徴的な並び。
PATTERNS = (
    ("春の大三角", True, ((2, 15, 63, 2),)),
    ("夏の大三角", True, ((4, 20, 11, 4),)),
    ("秋の四辺形", True, ((55, 88, 93, 138, 55),)),
    ("冬の大三角", True, ((0, 7, 9, 0),)),
    ("北斗七星", False, ((39, 70, 34, 239, 86, 81, 37, 239),)),
    ("カシオペヤ座", False, ((75, 72, 64, 109, 246),)),
    ("オリオン座", False, ((9, 27, 74, 6, 57, 32, 9), (74, 30, 32))),
    ("はくちょう座", False, ((20, 71, 186), (92, 71, 149))),
)
LABELS = (*celestial.PLANET_NAMES, *NAMES.values(), *(v[0] for v in PATTERNS))
STAR_COUNT = max(max(NAMES), max(max(path) for _,_,paths in PATTERNS for path in paths))+1

# メニュー・追尾カメラ・コマンドラインは同じキーで天体を指定する。
TARGETS = {
    "sun": "太陽", "moon": "月",
    **dict(zip(("mercury","venus","mars","jupiter","saturn"), celestial.PLANET_NAMES)),
    **{f"s{i}": name for i,name in NAMES.items()},
    **{f"g{i}": group[0] for i,group in enumerate(PATTERNS)},
}
_GROUPS = [sorted({j for path in paths for j in path}) for _,_,paths in PATTERNS]


def sightline(key, day, hour):
    """描画と同じ座標系で方向を返す。星の並びは構成する星の方向の平均を使う。"""
    sun,moon,_,rotation = celestial.positions(day,hour)
    if key in ("sun","moon"):
        return sun if key == "sun" else moon
    name = TARGETS[key]
    if name in celestial.PLANET_NAMES:
        v = celestial.planets(day,hour)[celestial.PLANET_NAMES.index(name),:3]
    elif key.startswith("s"):
        v = celestial.read_stars()[int(key[1:]),:3]
    else:
        v = celestial.read_stars()[_GROUPS[int(key[1:])],:3].mean(axis=0)
    d = rotation @ v
    return d/np.linalg.norm(d)


VERTEX = """#version 330 core
uniform vec2 uSize;
uniform mat3 uRay;
uniform vec3 uToMoon;
uniform float uMoonSize;
uniform sampler2D uDepth;
in vec2 aXY, aUV, aPoint;
in float aType;
out vec2 vUV;
out float vAlpha;
flat out int vType;
""" + sky_shaders.LOOKUP + """
void main() {
    vec2 xy = aXY/uSize;
    vec2 pt = aPoint/uSize;
    vec3 dir = normalize(uRay*vec3(pt*2.-1.,1.));
    gl_Position = vec4(xy*2.-1., .0, 1.);
    vType = int(aType);
    vUV = aUV;
    float fade = smoothstep(.20,.73,dome(dir).a) * smoothstep(.063,.178,dir.y);
    fade *= smoothstep(uMoonSize*1.1,uMoonSize*1.6, length(dir-uToMoon));
    // ラベルは星そのものがビルに隠れた時点で消す。線の遮蔽は画素ごとに判定する。
    if (aType >= .0 && textureLod(uDepth,pt,.0).r < .9999999) fade = .0;
    vAlpha = fade;
}
"""

FRAGMENT = """#version 330 core
uniform sampler2D uLabels, uDepth;
uniform vec2 uSize;
uniform float uOpacity;
in vec2 vUV;
in float vAlpha;
flat in int vType;
out vec4 o;
void main() {
    vec2 q = gl_FragCoord.xy/uSize;
    if (vAlpha <= .0 || textureLod(uDepth,q,.0).r < .9999999) discard;
    float a = uOpacity*vAlpha;
    if (vType < 0) {
        float dash = vType == -2 ? smoothstep(-.34,.24,cos(vUV.x*.592)) : 1.;
        a *= (1.-smoothstep(.12,.93,abs(vUV.y)))*dash;
        vec3 col = vType == -2 ? vec3(.53,.93,.97) : vec3(.64,.81,1.);
        o = vec4(col, a*.56);
    } else {
        vec4 glyph = texture(uLabels,vUV);
        vec3 col = vType == 0 ? vec3(.92,.95,1.) : vType == 1 ? vec3(1.,.828,.53) : vec3(.535,.916,.982);
        o = vec4(mix(vec3(.034,.066,.120),col,min(1.,glyph.r*1.12)),a*glyph.a);
    }
}
"""

_CORNERS = np.array([[0,0], [1,0], [1,1], [0,0], [1,1], [0,1]], dtype="f4")


class Guide:
    def __init__(self, ctx, catalog, make_labels):
        self.ctx = ctx
        self.catalog = catalog[:STAR_COUNT]
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        size, pixels, self.cells = make_labels(LABELS)
        self.sheet = ctx.texture(size, 4, pixels)
        self.sheet.build_mipmaps()
        self.sheet.filter = (moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
        # 1 文字列または 1 線分ごとに 2 三角形を 1 回の描画にまとめる。
        capacity = len(LABELS) + sum(len(path)-1 for _,_,paths in PATTERNS for path in paths)
        self.data = np.empty((capacity, 6, 7),dtype="f4")
        self.buffer = ctx.buffer(reserve=self.data.nbytes, dynamic=True)
        self.vao = ctx.vertex_array(self.program,
            [(self.buffer,"2f 2f 2f 1f","aXY","aUV","aPoint","aType")])
        self.key = None

    def release(self):
        for o in (self.vao,self.buffer,self.sheet,self.program):
            o.release()

    def _line(self, a, b, dashed):
        delta = b-a
        length = float(np.hypot(*delta))
        if length < 9.*self.scale:
            return
        axis = delta/length
        across = np.array([-axis[1],axis[0]])*1.24*self.scale
        t = 4.*self.scale + _CORNERS[:,:1]*(length-8.*self.scale)
        v = _CORNERS[:,1:2]*2.-1.
        quad = self.data[self.used]
        quad[:,4:6] = a + t*axis
        quad[:,:2] = quad[:,4:6] + v*across
        quad[:,2:3] = t/self.scale
        quad[:,3:4] = v
        quad[:,6] = -2 if dashed else -1
        self.used += 1

    def _label(self, point, name, style):
        ix, iy, w, h = self.cells[name]
        scale = self.scale * (.466 if style == 2 else .5)
        width, height = round(w*scale), round(h*scale)
        x, y = point
        gap = 6.*self.scale
        if style == 2:
            offsets = [(-width*.5,dy) for dy in (-height*.5,-height*1.41,height*.46)]
            offsets.extend(((width*.57,-height*.5),(-width*1.57,-height*.5)))
        else:
            offsets = ((gap,gap*.4), (gap,-height-gap*.4), (-width-gap,gap*.4),
                       (-width-gap,-height-gap*.4), (-width*.5,gap), (-width*.5,-height-gap))
        for dx,dy in offsets:
            l,b = round(x+dx),round(y+dy)
            r,t = l+width,b+height
            if l < 3 or b < 3 or r > self.size[0]-3 or t > self.size[1]-3:
                continue
            if any(l < x1 and r > x0 and b < y1 and t > y0 for x0,y0,x1,y1 in self.busy):
                continue
            quad = self.data[self.used]
            quad[:,:2] = (l,b) + _CORNERS*(width,height)
            quad[:,2:4] = ((ix,iy+h) + _CORNERS*(w,-h)) / self.sheet.size
            quad[:,4:6] = point
            quad[:,6] = style
            self.used += 1
            self.busy.append((l,b,r,t))
            return

    def _layout(self, cam, sun, size):
        self.size = size
        self.scale = max(.97, min(2.25, (size[1]/800.)**.67))
        self.used = 0
        # 最初の 247 星に対象の恒星がすべて入る。昼夜の境目で使う惑星位置も同じもの。
        stars = self.catalog
        xyz = np.vstack((stars, sun["planets"][:,:3])) @ sun["stars"].T
        p = xyz @ cam["vp"][[0,1,3], :3].T
        ok = (p[:,2] > .01) & (xyz[:,1] > .025)
        xy = (p[:,:2]/np.maximum(.01,p[:,2:])*.5+.5)*size
        visible = ok & (xy.min(axis=1)>0.) & ((xy-size).max(axis=1)<0.)
        labels, groups, anchors = [], [], set()
        for j,name in enumerate(celestial.PLANET_NAMES):
            if visible[len(stars)+j]:
                labels.append((xy[len(stars)+j],name,1))
        for j,name in NAMES.items():
            if visible[j]:
                labels.append((xy[j],name,0))
        for name,dash,paths in PATTERNS:
            members = set()
            for path in paths:
                members.update(path)
                for i,j in zip(path,path[1:]):
                    if ok[i] and ok[j] and (visible[i] or visible[j]):
                        self._line(xy[i],xy[j],dash)
            indices = list(members)
            anchors.update(indices)
            if visible[indices].sum() >= len(indices)*.75:
                groups.append((xy[indices].mean(axis=0),name,2))
        r = 4.3*self.scale
        self.busy = [(x-r,y-r,x+r,y+r) for (x,y),_,_ in labels]
        for j in anchors:
            if visible[j] and j not in NAMES:
                x,y = xy[j]
                self.busy.append((x-r,y-r,x+r,y+r))
        for args in labels+groups:
            self._label(*args)
        if self.used:
            self.buffer.write(self.data[:self.used])

    def draw(self, cam, sky, depth, size):
        sun = sky.sun
        if sun.get("planets") is None or sky.star_intensity <= .0 or sky.dome.oc >= .985:
            return
        alpha = min(1.,max(.0,(-float(sun["sun"][1])-.059)*9.))*min(1.,sky.star_intensity*2.)
        if alpha < .01:
            return
        key = (size, cam["vp"][:,:3].tobytes(), sun["stars"].tobytes())
        if self.key != key:
            self._layout(cam,sun,size)
            self.key = key
        if not self.used:
            return
        p = self.program
        sky.bind(p)
        self.sheet.use(0)
        depth.use(1)
        p["uLabels"].value = 0
        p["uDepth"].value = 1
        p["uSize"].value = size
        p["uOpacity"].value = alpha
        ray = np.linalg.inv(cam["vp"][[0,1,3],:3])
        p["uRay"].write(np.ascontiguousarray(ray.T,dtype="f4"))
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.DEFAULT_BLENDING
        self.vao.render(moderngl.TRIANGLES, vertices=6*self.used)
        self.ctx.disable(moderngl.BLEND)
        self.ctx.enable(moderngl.DEPTH_TEST)
