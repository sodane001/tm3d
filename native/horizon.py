"""札幌市街の先を囲む遠景。標高タイルの加工は tools/make_horizon.py で行う。

遠方の地形は描画する距離と深度の範囲外にある。天空図と同じ方位・仰角に
遠い帯から順に投影して距離だけ記録し、雲と一緒に陰影と大気遠近を合成する。
"""

from pathlib import Path

import moderngl
import numpy as np


# 下 25 % は水平線から真下まで。水平線に多くの画素を割り当てる。
PROJECTION = """
float domeY(float y) {
    float a = asin(clamp(y,-1.,1.));
    if (a < .0) return .25*(1.+atan(a*7.)/atan(10.99557429));
    return .25+.75*pow(a*.636619772,.826446281);
}
"""

DEM = """
uniform sampler2D uHillsNear, uHillsFar;
uniform vec3 uReliefEye;
uniform float uOriginHeight;
float land(vec2 p) {
    float square = max(abs(p.x),abs(p.y));
    float gap = smoothstep(12.71,14.31,square);
    float n = .0, f = .0;
    if (gap < 1.) n = textureLod(uHillsNear, p / (1025.*.028) + .5, .0).r;
    if (gap > .0) f = textureLod(uHillsFar, p / (1537.*.056) + .5, .0).r;
    return .001*mix(n, f, gap);
}
"""

PROFILE_VS = """#version 330 core
uniform float uCols, uRings, uStart;
uniform vec4 uCoverage;
out float vDistance;
""" + DEM + PROJECTION + """
void main() {
    float u = float(gl_VertexID / 2) / uCols;
    float angle = (u*uCoverage.z + uCoverage.x - .5) * 6.28318530718;
    vec2 ray = vec2(sin(angle),cos(angle));
    // 地図の外周の少し内側から。近い帯を細かくし、遠くの帯は粗く取る。
    vec2 start = (vec2(3.62) - sign(ray)*uReliefEye.xz) / max(abs(ray),vec2(.00001));
    float first = max(.57,min(uStart,min(start.x,start.y)));
    float t = float(gl_InstanceID + (gl_VertexID & 1)) / uRings;
    float r = t >= 1. ? first : mix(39., first, t*(1.735-.735*t));
    vec2 p = uReliefEye.xz + r*ray;
    float height = land(p) - uReliefEye.y - uOriginHeight - r*r/12742.;
    float q = domeY(height*inversesqrt(height*height+r*r));
    // 標高の接続部や視点が高いときでも、山の裾に夕焼けの線が透けないようにする。
    if (t > 1.) q = 0.;
    gl_Position = vec4(2.*u - 1., 2.*(q-uCoverage.y)/uCoverage.w - 1., 0., 1.);
    vDistance = r;
}
"""
PROFILE_FS = """#version 330 core
in float vDistance;
out vec4 o;
void main() {
    o = vec4(vDistance,.0,.0,.0);
    gl_FragDepth = vDistance/42.;
}
"""

# 遠景の建物。外接矩形の影を天空図に投影し、画素の中心から向かう光線を
# 回転した箱と交差させて、正面・側面・屋根の最も近い位置と向きを記録する。
BLOCK_VS = """#version 330 core
in vec4 aBlock;                     // x, z, 標高、高さ（m）
in vec4 aSides;                     // 幅・奥行き・長辺の向き
uniform vec4 uCoverage;
uniform float uStart;
flat out vec4 vShape;
flat out vec4 vBasis;
flat out vec2 vAxis;
out vec2 vMeters;
""" + DEM + PROJECTION + """
void main() {
    vec2 center = aBlock.xy*.001;
    vec2 offset = center-uReliefEye.xz;
    float r = length(offset);
    gl_Position = vec4(2.,2.,2.,1.);
    if (r < .58 || (r < uStart && max(abs(center.x),abs(center.y)) < 3.53)) return;
    float az = .5+atan(offset.x,offset.y+1e-10)*.159154943;
    float mid = uCoverage.x+.5*uCoverage.z;
    float rel = fract(az-mid+.5)-.5;
    if (abs(rel) > .5*uCoverage.z+.018) return;
    vec2 along = offset/r;
    vec2 axis = aSides.zw, other = vec2(-axis.y,axis.x);
    vec2 ray = vec2(dot(axis,along),dot(other,along));
    float width = dot(aSides.xy,abs(ray.yx));
    float reach = .5*dot(aSides.xy,abs(ray));
    float ground = land(center);
    float base = clamp(aBlock.z*.001,ground-.0015,ground+.0015);
    float bottom = base-uReliefEye.y-uOriginHeight-r*r/12742.;
    float margin = (abs(bottom)*1000.+aBlock.w)*reach/max(120.,r*1000.-reach);
    vec2 uv = vec2(gl_VertexID&1,gl_VertexID>>1);
    vMeters = vec2((uv.x-.5)*width,mix(-4.-margin,aBlock.w+margin,uv.y));
    float z = bottom+vMeters.y*.001;
    float x = 2.*(rel+vMeters.x*.000159154943/r)/uCoverage.z;
    float y = (domeY(z*inversesqrt(z*z+r*r))-uCoverage.y)/uCoverage.w;
    gl_Position = vec4(x,2.*y-1.,r/21.-1.,1.);
    float seed = fract(float(gl_InstanceID)*.61803399);
    vBasis = vec4(ray,.5*aSides.xy);
    vAxis = axis;
    vShape = vec4(r,aBlock.w,bottom/r,seed);
}
"""

BLOCK_FS = """#version 330 core
flat in vec4 vShape;
flat in vec4 vBasis;
flat in vec2 vAxis;
in vec2 vMeters;
out vec4 o;
void main() {
    vec2 ray = vBasis.xy;
    vec2 side = vec2(ray.y,-ray.x);
    vec2 halfSize = vBasis.zw;
    vec2 p = side*vMeters.x;
    vec2 inv = (2.*step(vec2(.0),ray)-1.)/max(vec2(.00001),abs(ray));
    vec2 mid = -p*inv, extent = abs(inv)*halfSize;
    vec2 a = mid-extent, b = mid+extent;
    float entry = max(a.x,a.y), leave = min(b.x,b.y);
    float slope = vShape.z+vMeters.y*.001/vShape.x;
    float y = vMeters.y + slope*entry;
    bool roof = y > vShape.y;
    if (roof) {
        if (slope>=.0) discard;
        entry = (vShape.y-vMeters.y)/slope;
    }
    if (entry > leave || y < -4.) discard;
    vec2 hit = p+entry*ray;
    float x = a.x > a.y ? hit.y+halfSize.y : hit.x+halfSize.x;
    vec2 n = a.x > a.y ? -sign(ray.x)*vAxis : -sign(ray.y)*vec2(-vAxis.y,vAxis.x);
    float angle = atan(n.y,n.x+1e-9);
    float face = 1.+floor((angle+3.142)*8.)+vShape.w*.82;
    float dist = vShape.x+entry*.001;
    gl_FragDepth = dist/42.;
    o = vec4(dist, x, min(y,vShape.y), roof ? -face : face);
}
"""

# 雲のシェーダーに埋め込む。地面と同じ積雪・照明。
SHADING = DEM + """
uniform sampler2D uRelief, uDistrict;
uniform vec4 uCoverage;
uniform float uGroundSnow, uTown;
float houseHash(vec2 p) {
    vec3 q = fract(p.xyx*vec3(.117,.263,.227));
    q += dot(q,q.yzx+19.74);
    return fract((q.x+q.y)*q.z);
}
vec3 blocks(vec4 info, vec3 d) {
    float code = abs(info.a);
    float angle = (floor(code)-.5)*.125-3.142;
    float seed = fract(code)*1.22;
    float r = info.x;
    float roof = step(info.a,.0);
    vec3 normal = mix(vec3(cos(angle),.0,sin(angle)),vec3(.0,1.,.0),roof);
    vec2 cell = (info.yz+seed)*vec2(.363,.302);
    float office = step(.80,seed);
    float pane = houseHash(floor(cell)+floor(seed*332.));
    float tint = fract(91.*seed);
    vec3 base = mix(vec3(.39,.391,.415),vec3(.752,.683,.601),tint);
    base = mix(base,vec3(.546,.591,.654),office*.86);
    vec3 season = mix(vec3(.26,.278,.315),vec3(.91,.95,1.),uGroundSnow);
    base = mix(base,season,roof);
    float band = smoothstep(.3,.45,fract(cell.y))*(1.-smoothstep(.91,.99,fract(cell.y)));
    float detail = 1.-smoothstep(.78,3.7,r*uArea.z*5270./uRes.x);
    float mask = mix(.62,band,detail)*(1.-roof);
    float direct = max(.0,dot(normal,uSun))*(1.-uOvercast);
    float low = 1.-smoothstep(.0,.39,uSun.y);
    vec3 sun = mix(vec3(1.,.955,.867),vec3(1.,.475,.211),low);
    vec3 light = base*(vec3(.66,.70,.806)+sun*direct*.71);
    light *= 1.-mask*mix(.14,.42,pane);
    light += pow(max(.0,dot(reflect(d,normal),uSun)),27.)*sun*direct*mask*.44;
    light *= .56+.44*smoothstep(-.12,.18,uSun.y);
    light *= mix(.58,1.,smoothstep(-6.,.0,info.z));
    vec3 warm = mix(vec3(.845,.451,.198),vec3(.965,.865,.728),fract(seed*71.));
    warm = mix(warm,vec3(.543,.676,.954),office*.86);
    float access = smoothstep(.0,3.,info.z);
    float on = smoothstep(.81-office*.25,.99-office*.19,pane);
    float windows = (on*.99+.018)*mask*mix(.66,1.,detail);
    windows += .18*smoothstep(.59,.93,houseHash(vec2(floor(seed*744.),8.)))*(1.-access);
    windows *= smoothstep(-2.,.24,info.z)*(1.-roof);
    vec3 night = vec3(.034,.043,.065)+.056*roof*uGroundSnow;
    night += warm*(windows+.019)*(.68+.27*office);
    return mix(light,night,uNight);
}
void hills(in vec2 q, in vec3 d, inout vec3 color, inout float trans) {
    if (q.y >= .499 || q.y < .001) return;
    vec2 uv = (q-uCoverage.xy)/uCoverage.zw;
    float row = .25*uArea.w/(uRes.y*uCoverage.w);
    vec4 lo = textureLod(uRelief,uv-vec2(.0,row),.0);
    vec4 hi = textureLod(uRelief,uv+vec2(.0,row),.0);
    float a = lo.r;
    float b = hi.r;
    float r = a > .0 ? a : b;
    if (r < .001) return;
    float cover = (a > .0 && b > .0 ? 1. : .5);
    float eye = max(abs(uReliefEye.x),abs(uReliefEye.z));
    cover *= (1. - smoothstep(3.9,5.,eye)) * (1.-smoothstep(1.83,3.52,uReliefEye.y));
    cover *= smoothstep(.0,.021,q.y);
    if (cover <= .0) return;

    vec2 p = uReliefEye.xz + normalize(d.xz)*r;
    float h = land(p);
    float t = mix(.028,.056,smoothstep(12.,14.,r));
    vec2 dx = vec2(t,.0), dz = dx.yx;
    vec3 norm = normalize(vec3(land(p-dx)-land(p+dx),2.*t,land(p-dz)-land(p+dz)));
    vec3 toLight = uSun.y > -.036 ? uSun : uMoon;
    float lighting = clamp(dot(toLight,norm),.0,1.);
    float blocked = 0.;
    for (int i=0; i<9; i++) {
        float l = .097*pow(1.67,float(i));
        float y = land(p+toLight.xz*l) - h - toLight.y*l;
        blocked = max(blocked,smoothstep(.0,.06,y/max(.33,l)));
    }
    lighting *= (1.-.88*blocked)*(1.-uOvercast);
    vec2 forest = field(vec3(p*.72,h*.29));
    vec2 canopy = field(vec3(p*2.6,h));
    float grain = forest.g*.45 + forest.r*.27 + canopy.r*.28;
    if (uArea.z < .32) {
        // 望遠時には林冠の小さな陰影まで見せ、遠くの斜面では薄める。
        float speckle = field(vec3(p*8.8,h*1.5)).x-.5;
        grain += speckle*.45*(1.-smoothstep(.05,.32,uArea.z))*(1.-smoothstep(9.,23.,r));
    }
    float frost = smoothstep(.44,.94,norm.y+.14*grain) * uGroundSnow;
    float snow = frost*mix(.76,1.,smoothstep(.29,.77,h+.29*grain));
    float woods = smoothstep(.026,.246,h) * (.3+min(.7,norm.y));
    vec3 green = mix(vec3(.177,.234,.252), vec3(.094,.177,.122), woods);
    vec3 sunCol = mix(vec3(1.),vec3(1.,.584,.265),1.-smoothstep(.0,.47,uSun.y));
    vec3 mountain = mix(green,vec3(.82,.894,.969),snow*(.58+.36*grain));
    mountain *= .62+.72*grain;
    mountain *= vec3(.67,.74,.894) + 1.14*sunCol*lighting;
    mountain = mix(mountain,vec3(.029,.032,.047) + (.047*grain+.129*snow)*lighting*uMoonLight,
                   1.-smoothstep(-.127,.086,uSun.y));

    // 距離が離れた尾根は薄く青くする。夕陽の方向には赤い大気散乱を重ねる。
    float haze = 1.-exp(-(.058+.216*uOvercast)*r-.14);
    float intoLight = pow(max(.0,dot(d,uSun)),6.) * smoothstep(-.11,.008,uSun.y);
    float glow = intoLight*smoothstep(1.5,9.8,r);
    vec3 air = mix(color,mix(uHorizon,uZenith,.42),.58-.26*glow);
    air += vec3(.083,.044,.014)*intoLight;
    haze = mix(haze,(1.-exp(-(.071+.234*uOvercast)*r)),uNight*.86);
    if (uTown > .0) {
        float density = textureLod(uDistrict,p/40.96+.5,.0).r;
        vec3 streets = mix(vec3(.285,.318,.369),vec3(.589,.602,.617),grain);
        streets = mix(streets,vec3(.796,.851,.857),uGroundSnow*.46);
        float points = smoothstep(.68,.967,houseHash(floor(p*86.)));
        vec3 night = vec3(.058,.058,.089)+vec3(.794,.478,.253)*(.053+.89*points);
        streets = mix(streets*(.68+.4*lighting),night,uNight);
        mountain = mix(mountain,streets,smoothstep(.006,.85,density));
        float developed = density;
        if (lo.a!=.0 || hi.a!=.0) {
            vec3 left = lo.a!=.0 ? blocks(lo,d) : mountain;
            vec3 right = hi.a!=.0 ? blocks(hi,d) : mountain;
            vec3 housing = a==.0 ? right : b==.0 ? left : (left+right)*.5;
            // 山腹のまばらな建物は、林と空気の色を反映してなじませる。
            float slope = smoothstep(.035,.24,h)*(1.-density*.86);
            mountain = mix(housing,mountain,(.081+.70*slope)*(1.-.66*uNight));
            developed = 1.-slope;
        }
        // 立体地図と同じ減衰でつなぎ、平地にある遠い家だけが濃くなるのを防ぐ。
        float plain = 1.-smoothstep(.029,.112,h);
        float urban = max(developed,plain);
        urban *= 1.-.82*smoothstep(.019,.16,h)*(1.-density*.83);
        float alt = max(.001,(uReliefEye.y-.12)*1.10);
        float km = r*mix((1.-exp(-alt))/alt,1.,.66*uOvercast);
        float fog = (1.-exp(-pow(km*max(.145,uOvercast*.53),2.)))*(1.-.45*uNight);
        float haze2 = (1.-exp(-km*.4))*.47*(1.-.74*uNight);
        vec3 glare = sunCol*intoLight*(1.-uOvercast);
        vec3 mist = mix(mountain,mix(uHorizon,uZenith,.3)+glare*.10,haze2);
        mist = mix(mist,uHorizon+glare*.22,fog);
        float farAir = smoothstep(7.,21.,r);
        mountain = mix(mountain,mist,urban*(1.-.32*farAir));
        haze *= 1.-urban*(1.-.35*farAir);
    }
    mountain = mix(mountain,air,haze);
    float blend = mix(.86,1.,smoothstep(.023,.175,h)) * (1.-smoothstep(29.,39.,r));
    if (uTown > .0 && r < 23.) blend = 1.;
    color = mix(color,mountain,blend*cover);
    trans *= 1.-cover;
}
"""


class Hills:
    def __init__(self, ctx, origin=None, shared=None):
        self.ctx = ctx
        self.eye = None
        self.fbo = self.profile = self.depth = None
        self.shared = shared
        if shared:
            # 望遠用に領域と深度を分ける。固定の地形・建物とプログラムは全天用を共用。
            for name in ("program","vao","town","blocks","density","count","dem","alt","offset"):
                setattr(self,name,getattr(shared,name))
            return
        self.program = ctx.program(vertex_shader=PROFILE_VS, fragment_shader=PROFILE_FS)
        self.vao = ctx.vertex_array(self.program, [])
        self.town = ctx.program(vertex_shader=BLOCK_VS,fragment_shader=BLOCK_FS)
        self.dem = []
        with np.load(Path(__file__).resolve().parent / "data" / "sapporo_hills.npz") as data:
            lat, lon, height = data["origin"]
            self.alt = .001*(height if origin is None else origin[2])
            self.offset = np.zeros(3)
            if origin is not None:
                self.offset[[0,2]] = (81.33*(origin[1]-lon), 111.32*(lat-origin[0]))
            for tag in ("near", "far"):
                grid = (data[tag]*np.float32(.5)).astype("f2")
                tex = ctx.texture(grid.shape[::-1], 1, grid, dtype="f2")
                tex.repeat_x = tex.repeat_y = False
                tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                self.dem.append(tex)
        with np.load(Path(__file__).resolve().parent/"data"/"sapporo_skyline.npz") as data:
            records = data["blocks"]/data["scale"].astype("f4")
            self.count = len(records)
            angle = records[:,6]
            parameters = np.column_stack((records[:,:6],np.cos(angle),np.sin(angle)))
            self.geometry = ctx.buffer(np.ascontiguousarray(parameters,"f4"))
            self.blocks = ctx.vertex_array(self.town,[(self.geometry,"4f 4f /i","aBlock","aSides")])
            urban = data["density"]
            self.density = ctx.texture(urban.shape[::-1],1,urban)
            self.density.repeat_x = self.density.repeat_y = False

    def release(self):
        objects = [self.fbo,self.profile,self.depth]
        if not self.shared:
            objects += self.dem+[self.vao,self.program,self.blocks,self.geometry,self.town,self.density]
        for item in objects:
            if item is not None:
                item.release()

    def _terrain(self, p):
        for i, key in enumerate(("uHillsNear","uHillsFar")):
            p[key].value = 2+i
            self.dem[i].use(2+i)
        p["uReliefEye"].value = tuple(self.eye)
        p["uCoverage"].value = self.area

    def bind(self, p):
        self._terrain(p)
        self.profile.use(4)
        p["uRelief"].value = 4
        self.density.use(6)
        p["uDistrict"].value = 6
        p["uTown"].value = self.cutoff

    def update(self, res, pos, area=(0.,0.,1.,.5), cutoff=.0):
        if self.profile is None or res != self.profile.size:
            if self.fbo is not None:
                self.fbo.release()
                self.profile.release()
                self.depth.release()
            self.profile = self.ctx.texture(res, 4, dtype="f2")
            self.depth = self.ctx.depth_renderbuffer(res)
            self.profile.repeat_x = area[2] == 1.
            self.profile.repeat_y = False
            self.profile.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.fbo = self.ctx.framebuffer([self.profile],self.depth)
            self.eye = None
        eye = np.array(pos)*.001 + self.offset
        if (self.eye is not None and self.area == area and self.cutoff == cutoff
                and max(abs((eye-self.eye)*[1.,6.,1.])) < min(.014,.046*area[2])):
            return
        self.eye, self.area, self.cutoff = eye, area, cutoff
        self.fbo.use()
        self.ctx.viewport = (0,0,*res)
        self.fbo.clear(depth=1.)
        if max(abs(eye[[0,2]])) >= 5. or eye[1] > 3.52 or area[1] >= .5:
            return
        p = self.program
        self._terrain(p)
        p["uOriginHeight"].value = self.alt
        p["uStart"].value = cutoff*.88 if cutoff else 39.
        rings = min(464, max(224, res[0] // 5))
        if area[2] < .42:
            rings = max(rings,680)
        p["uCols"].value = float(res[0])
        p["uRings"].value = float(rings)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.vao.render(moderngl.TRIANGLE_STRIP, vertices=(res[0]+1)*2, instances=rings+1)
        if cutoff and area[1]<.39:
            p = self.town
            self._terrain(p)
            p["uOriginHeight"].value = self.alt
            p["uStart"].value = cutoff
            self.blocks.render(moderngl.TRIANGLE_STRIP,vertices=4,instances=self.count)
        self.ctx.disable(moderngl.DEPTH_TEST)
