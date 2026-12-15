"""噴水の近景。水盤とノズルの位置を読み取り、噴流・落水・着水時のしぶきを重力に沿って描く。"""
import math

import moderngl
import numpy as np
import sky_shaders

GRAVITY = 9.80665
MAX_VISIBLE = 8


def emitters(basins, positions, colors):
    """models.fountain の下段・上段と、外周の噴き口の位相を決定する。"""
    if not len(basins) or colors is None:
        return []
    out = []
    jets = positions[colors[:,3] == 254]
    for b in basins:
        centre = b[:3]
        same = np.linalg.norm(basins[:,[0,2]]-centre[[0,2]],axis=1) < .04
        cluster = basins[same]
        if b[1] > cluster[:,1].min() + .01:
            continue
        top = cluster[np.argmax(cluster[:,1])]
        r = float(b[6])+.41
        inner = (r-.46)*.84
        m = max(6, min(24,round(r*2.4)))
        direction = jets[:,[0,2]]-centre[[0,2]]
        near = np.abs(np.linalg.norm(direction,axis=1) - inner) < .049
        if not near.any():
            continue
        # 円周上に等間隔にある噴き口。中心から見た偏角の m 倍が全て同じ角度になる。
        angles = np.arctan2(direction[near,1],direction[near,0])
        phase = np.angle(np.mean(np.exp(1j*m*angles))) / m
        out.append((b,top,r,m,phase))
    return out


def particles(source, seed):
    """初速と寿命だけを保持し、描画フレームごとの位置は GPU で計算する。"""
    b,top,r,count,phase = source
    rng = np.random.default_rng(seed)
    groups = []

    def drops(xz, landing, level, fall, height, radius, kind):
        # Δy = 初速 t − g t² / 2 。下段の傾斜に合わせ、水の出る高さと戻る高さをそれぞれ補正。
        n = len(xz)
        start = level[1] - xz @ level[[3,5]] + (.055 if kind == 1 else .018)
        end = fall[1] - landing @ fall[[3,5]]
        vy = np.sqrt(2.*GRAVITY*height)
        life = (vy + np.sqrt(np.maximum(.01,vy*vy+2.*GRAVITY*(start-end))))/GRAVITY
        speed = (landing-xz) / life[:,None]
        groups.append(np.column_stack((xz[:,0]+b[0],start,xz[:,1]+b[2],speed[:,0],vy,speed[:,1],
                                       life,rng.random(n),radius, np.full(n,kind))))

    def radial(theta):
        return np.column_stack((np.cos(theta),np.sin(theta)))

    large = top[1] > b[1]+.20
    spill = float(top[6]+.12) if large else 0.
    head = min(8.,1.6+r*.55) if large else min(3.,1.2+r*.5)
    reach = min(.27*head,spill-.2 if large else (r-.46)*.45)
    # 同じ噴き上げでも、まとまった芯・散った水・細かい飛沫で初速を分ける。
    n = int(3100 + 430*head)
    theta = rng.uniform(.0,math.tau,n)
    axis = radial(theta)
    spray = rng.random(n) < .22
    extent = rng.uniform(.24,1.05,n) * reach * np.where(spray,1.38,.93)
    height = head * np.clip(rng.normal(.92,.037 + spray*.108,n),.29,1.10)
    radii = rng.uniform(.013,.047,n) * np.where(spray,.57,1.)
    drops(axis*rng.uniform(.0,.087,(n,1)),axis*extent[:,None],top,top,height,radii,0)
    # ウォーターカーテンは上の水盤から下へあふれる水。
    if large:
        n = int(1700*spill)
        angle = rng.uniform(.0,math.tau,n)
        axis = radial(angle)
        p = axis * (spill+.043)
        q = axis * (spill+rng.uniform(.085,.36,(n,1)))
        drops(p,q,top,b,rng.uniform(.012,.061,n),rng.uniform(.014,.047,n),2)
        splashes = axis*(spill+rng.uniform(.08,.39,(n,1)))
        drops(splashes,splashes+rng.normal(.0,.21,(n,2)),b,b,rng.uniform(.014,.184,n),rng.uniform(.009,.027,n),3)
    # 下段の噴流は計測した噴き口から中央へ。着水側だけ少し広げる。
    inner = (r-.46)*.84
    dest = spill+.45 if large else (r-.46)*.3
    n = count * 252
    angle = phase + math.tau*(np.arange(n)%count)/count
    axis = radial(angle)
    nozzle = axis*inner + rng.normal(.0,.010,(n,2))
    end = axis*dest + rng.normal(.0,.070,(n,2))
    offset = rng.random(n)<.096
    heights = min(.8+r*.2,3.) * (1.+rng.normal(.0,.011+.047*offset,n))
    drops(nozzle,end,b,b,heights,rng.uniform(.012,.029,n),1)
    drops(end,end+rng.normal(.0,.189,(n,2)),b,b,rng.uniform(.005,.26,n)**1.21,rng.uniform(.006,.022,n),3)
    packed = np.concatenate(groups,axis=0).astype("f4")
    rng.shuffle(packed)
    return packed


class Fountains:
    def __init__(self, ctx, sources):
        self.ctx = ctx
        self.sources = sources
        self.prog = ctx.program(vertex_shader=VS,fragment_shader=FS)
        self.stream = ctx.program(vertex_shader=STREAM_VS, fragment_shader=STREAM_FS)
        self.stream_vao = ctx.vertex_array(self.stream, [])
        self.items = []
        for i, source in enumerate(sources):
            data = particles(source, 30+i)
            buf = ctx.buffer(data)
            vao = ctx.vertex_array(self.prog,[(buf,"3f 3f 4f /i","aPosition","aVelocity","aLife")])
            self.items.append((buf,vao,len(data)))

    def visible(self, cam, rng):
        eye = cam["eye"]
        visible = []
        for i, (b,top,r,_,_) in enumerate(self.sources):
            if rng is not None and math.dist(b[:3],rng[0]) > rng[1]:
                continue
            dist = math.dist(b[:3],eye)
            if dist > 176.:
                continue
            q = cam["vp"][:,:3] @ b[:3] + cam["vp"][:,3]
            radius = r+7.
            if q[3] < -radius or np.any(np.abs(q[:2])-q[3] > radius*4.):
                continue
            visible.append((dist,i))
        return sorted(visible)[:MAX_VISIBLE]

    def set_basins(self, prog, cam, rng):
        data = np.zeros((MAX_VISIBLE,4),"f4")
        visible = self.visible(cam,rng)
        for k,(_,i) in enumerate(visible):
            b,top,_,_,_ = self.sources[i]
            data[k] = (*b[:3], b[6])
        prog["uBasins"].write(data)
        prog["uBasinCount"].value = len(visible)

    def render(self, cam, sun, time, size, scale, quality, rng, atmosphere, clip=None):
        visible = self.visible(cam,rng)
        if not visible:
            return
        ctx,p = self.ctx,self.prog
        p["uVP"].write(np.ascontiguousarray(cam["vp"].T,dtype="f4"))
        p["uTime"].value = time
        p["uNight"].value = float(sun["night"])
        p["uSize"].value = size
        p["uPx"].value = float(size[1]*scale)
        p["uPlane"].value = tuple(clip) if clip is not None else (.0,.0,.0,.0)
        p["uSunCol"].value = tuple(sun["col"])
        p["uSky"].value = tuple(sun["amb"])
        p["uSunDir"].value = tuple(sun["dir"])
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING
        core = self.stream
        atmosphere.bind(core)
        core["uVP"].write(np.ascontiguousarray(cam["vp"].T,dtype="f4"))
        core["uEye"].value = tuple(cam["eye"])
        core["uSunDir"].value = tuple(sun["dir"])
        core["uSunCol"].value = tuple(sun["col"])
        core["uNight"].value = float(sun["night"])
        core["uTime"].value = time
        core["uPlane"].value = tuple(clip) if clip is not None else (.0,.0,.0,.0)
        for dist,i in visible:
            b,top,r,m,phase = self.sources[i]
            fade = float(np.clip((162.-dist)/26.,0.,1.))
            core["uIntensity"].value = fade
            core["uCenter"].value = (*b[:3],float(r))
            core["uHeight"].value = (float(top[1]),float(b[3]),float(b[5]),float(phase))
            core["uCount"].value = m
            core["uCurtain"].value = False
            self.stream_vao.render(moderngl.TRIANGLES,vertices=6*6*36,instances=m)
            if top[1] > b[1]+.2:
                core["uCurtain"].value = True
                self.stream_vao.render(moderngl.TRIANGLES,vertices=6*96*12)
            _,vao,count = self.items[i]
            density = (1. if quality>=2 else .65) * np.clip(1.50-dist/72.,.29,1.)
            p["uStrength"].value = float(fade / math.sqrt(density))
            vao.render(moderngl.TRIANGLES,vertices=6,instances=int(count*density))
        ctx.disable(moderngl.BLEND)

    def release(self):
        for buf,vao,_ in self.items:
            vao.release()
            buf.release()
        self.prog.release()
        self.stream_vao.release()
        self.stream.release()


# 飛沫の内側の連続した水の芯。個々の噴き口と着水点をつなぐ細い円管と、上からあふれる水の膜。
STREAM_VS = """#version 330 core
uniform mat4 uVP;
uniform vec4 uCenter, uHeight;
uniform int uCount;
uniform bool uCurtain;
uniform float uTime;
out vec3 vPoint, vNormal;
out vec2 vParam;

void main() {
    ivec2 corner[6] = ivec2[6](ivec2(0,0),ivec2(1,0),ivec2(1,1),ivec2(1,1),ivec2(0,1),ivec2(0,0));
    int index = gl_VertexID / 6;
    int sides = uCurtain ? 96 : 6;
    ivec2 k = ivec2(index%sides,index/sides)+corner[gl_VertexID%6];
    float arc = 6.2831853*float(k.x)/float(sides);
    float t = float(k.y)/(uCurtain ? 12. : 36.);
    float radius = uCenter.w;
    float bowl = clamp(radius*.30,1.,3.2);
    float angle = uCurtain ? arc : uHeight.w + 6.2831853*float(gl_InstanceID)/float(uCount);
    vec2 axis = vec2(cos(angle),sin(angle));
    vec2 offset;
    float y;
    vec3 wobble = vec3(.0);
    if (uCurtain) {
        float r = bowl+.043+.161*t+.02*sin(angle*25.+uTime*2.)*t;
        offset = axis*r;
        y = mix(uHeight.x+.050,uCenter.y,t*t);
        vNormal = normalize(vec3(axis.x,.21/(.21+5.*t),axis.y));
    } else {
        float start = .84*(radius-.46);
        float end = uHeight.x > uCenter.y+.2 ? bowl+.45 : .30*(radius-.46);
        float h = min(.8+radius*.20,3.);
        offset = axis*mix(start,end,t);
        y = uCenter.y+.05*(1.-t) + 4.*h*t*(1.-t);
        vec3 tangent = vec3(axis.x*(end-start), 4.*h*(1.-2.*t), axis.y*(end-start));
        vec3 side = vec3(-axis.y,.0,axis.x);
        vNormal = side*cos(arc) + normalize(cross(tangent,side))*sin(arc);
        wobble = vNormal*(.018+.024*t)*(.92+.09*sin(angle*8.+t*34.-uTime*29.));
    }
    vPoint = vec3(uCenter.x+offset.x, y-dot(offset,uHeight.yz), uCenter.z+offset.y) + wobble;
    vParam = vec2(t,angle);
    gl_Position = uVP * vec4(vPoint,1.);
}
"""

STREAM_FS = """#version 330 core
in vec3 vPoint, vNormal;
in vec2 vParam;
uniform vec3 uEye, uSunDir, uSunCol;
uniform vec4 uPlane;
uniform float uTime, uNight, uIntensity;
uniform bool uCurtain;
layout(location=0) out vec4 o;
""" + sky_shaders.LOOKUP + """
void main() {
    if (dot(uPlane,vec4(vPoint,1.)) < .0) discard;
    vec3 v = normalize(uEye-vPoint);
    float wave = .62*sin(vParam.x*61.-uTime*33.+vParam.y*24.) + .38*sin(vParam.x*157.-uTime*42.+vParam.y*65.);
    if (uCurtain) wave = wave*.46+.54*sin(vParam.y*103.+vParam.x*6.7-uTime*1.6);
    vec3 n = normalize(vNormal + vec3(.32,-.23,.16)*wave);
    vec3 r = reflect(-v,n);
    float edge = pow(1.-abs(dot(v,n)),1.65);
    vec3 sky = dome(r).rgb;
    vec3 day = mix(vec3(.54,.691,.78),sky,.45) + vec3(.219,.244,.254)*edge;
    vec3 blue = mix(vec3(.21,.61,.93),vec3(.49,.74,1.04),vParam.x);
    vec3 tint = mix(day,blue,uNight);
    tint += uSunCol*pow(max(dot(r,uSunDir),.0),56.)*.75;
    float op = uCurtain ? .355+.22*wave : .78-.51*vParam.x+.08*wave;
    o = vec4(tint*(1.+.24*wave), uIntensity*(op + .15*edge));
}
"""


VS = """#version 330 core
in vec3 aPosition, aVelocity;
in vec4 aLife;
uniform mat4 uVP;
uniform vec4 uPlane;
uniform float uTime, uPx, uNight, uStrength;
uniform vec2 uSize;
uniform vec3 uSunDir, uSunCol, uSky;
out vec2 vUv;
out vec3 vLight;
out float vOpacity;

void main() {
    int id = gl_VertexID;
    vec2 corners[6] = vec2[6](vec2(-1.,-1.),vec2(1.,-1.),vec2(1.,1.),
                               vec2(1.,1.),vec2(-1.,1.),vec2(-1.,-1.));
    vUv = corners[id];
    float phase = fract(uTime / aLife.x + aLife.y);
    float age = phase*aLife.x;
    float kind = aLife.w;
    vec3 p = aPosition + age * aVelocity;
    p.y -= 4.903325*age*age;
    vec3 vel = aVelocity - vec3(.0,9.80665*age,.0);
    float drift = kind < .5 ? .122 : .026;
    p.xz += vec2(.88,-.33) * drift * (sin(uTime*1.47)*.76+.33) * phase*phase;
    vec4 clip = uVP*vec4(p,1.);
    if (clip.w < .04 || dot(vec4(p,1.),uPlane) < -.009) {
        gl_Position = vec4(2.,2.,2.,1.);
        vLight = vec3(.0);
        vOpacity = .0;
        return;
    }
    // 露光時間相当の長さだけ、速度を向きにした楕円で水滴を描く。
    vec4 velocity = uVP*vec4(vel,.0);
    vec2 motion = (velocity.xy*clip.w - velocity.w*clip.xy) * uSize / (2.*clip.w*clip.w);
    vec2 dir = normalize(motion+vec2(.001));
    float r = aLife.z*uPx/clip.w;
    float width = clamp(r,.68,42.);
    float halfLen = min(width*4.,width+length(motion)*.0062);
    vec2 q = dir * (vUv.y*halfLen) + vec2(-dir.y,dir.x)*(vUv.x*width);
    gl_Position = clip + vec4(q * 2. * clip.w / uSize,.0,.0);
    float spark = pow(max(.0, sin(aLife.y*2361.+age*24.)),25.);
    float scatter = max(.0,dot(normalize(vel+1e-4),uSunDir));
    vec3 day = vec3(.765,.854,.927) * (uSky*1.17+uSunCol*(.285+.34*scatter+.53*spark));
    float high = clamp((p.y-aPosition.y)*.47,.0,1.);
    vec3 cool = mix(vec3(.297,.756,1.098), vec3(.717,.817,1.08), high);
    vec3 night = cool*(.64 + .31*fract(aLife.y*36.)+.72*spark);
    if (kind > 2.5) night += vec3(.267,.16,.065);
    vLight = mix(day, night, uNight);
    float sizeFade = clamp(r/max(width,.01),.12,1.);
    float opacity = kind < .5 ? .83 : kind < 1.5 ? .65 : .53;
    vOpacity = uStrength*sizeFade * (.46+.31*fract(aLife.y*72.7)) * opacity;
}
"""

FS = """#version 330 core
in vec2 vUv;
in vec3 vLight;
in float vOpacity;
layout(location=0) out vec4 o;
void main() {
    float r2 = dot(vUv,vUv);
    float core = 1.-smoothstep(.0,.89,r2);
    float glint = exp(-dot(vUv-vec2(-.25,.36),vUv-vec2(-.25,.36))*14.);
    o = vec4(vLight*(.92+.56*glint+.17*core),min(.92,core*vOpacity));
}
"""
