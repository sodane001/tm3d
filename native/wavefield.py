"""細かい波とうねり。水深と波長から周期を求め、波高、傾き、曲率を同時に合成する。"""
from functools import lru_cache

import numpy as np


# 基準となる領域は 14 m 四方。GLSL 側は長さに応じて振幅と時間の尺度を変える。
LENGTH = 14.
PERIOD = 8.


@lru_cache(maxsize=1)
def spectrum(side=160, frames=120):
    """短い波は長い波より位相速度が遅い。有限水深と表面張力を含む分散関係を使う。

    周波数をループする長さの倍数に合わせる。流れに乗せる分や他の縮尺の波は別の時計で
    動かすので、合成後の水面全体が同じ時間で元に戻ることはない。
    """
    rng = np.random.default_rng(20716)
    freq = np.fft.fftfreq(side,d=LENGTH/side)*2*np.pi
    kx, kz = freq[None,:], freq[:,None]
    k = np.maximum(.00001,np.hypot(kx,kz))
    omega = np.sqrt((9.80665*k+.0000728*k**3)*np.tanh(k*.91))
    cycles = np.rint(omega*(PERIOD/(2*np.pi)))
    # 波数ごとに独立した位相。風下を中心に逆向きの波や横波も少し残す。
    forward = (kx*.81-kz*.586)/k
    direction = .17+.10*forward**2+.73*np.maximum(.0,forward)**2
    envelope = np.exp(-.5*(np.log(k/4.81)/.758)**2)*direction/k**2
    envelope *= np.clip(1.-(k/k.max())**4*4.,.0,1.)
    amplitude = (rng.standard_normal(k.shape)+1j*rng.standard_normal(k.shape))*envelope
    amp = np.stack((-1j*kx*amplitude, -1j*kz*amplitude, amplitude, k*k*amplitude))
    # 各成分の標準偏差を振幅の基準にする。復元用に、波高と傾きの比も残す。
    scale = np.sqrt(.5*np.sum(np.abs(amp)**2,axis=(1,2)))/side**2
    scale[:2] = np.sqrt(np.mean(scale[:2]**2))
    amp = np.ascontiguousarray(amp/(scale[:,None,None]*3.67),dtype='c8')
    table = np.empty((frames,side,side,4),dtype="u1")
    for t in range(frames):
        phase = np.exp(-2j*np.pi*(t/frames)*cycles).astype('c8')
        state = np.fft.ifft2(amp*phase).real
        table[t] = np.clip(128.+127.*state.transpose(1,2,0),.0,255.).astype('u1')
    table.flags.writeable=False
    return table, float(scale[2]/scale[0])


# GLSL 3.3 では頂点とフラグメントで同じ三次元テクスチャを読む。
# 長さを s 倍すると、深水波の周期は √s 倍。短波と長波は独立した位相で進む。
FIELD = """
uniform sampler3D uWaves;
uniform float uWaveGain, uHeightScale;
uniform int uFootingCount;
uniform vec4 uFootings[12];    // x,z、橋軸の水平単位ベクトル
vec4 wave(vec2 p, vec2 dx, vec2 dy, float width, float time) {
    float phase=time*.125*sqrt(14./width)+.5/120.;
    return textureGrad(uWaves, vec3(p/width,phase),vec3(dx/width,.0),vec3(dy/width,.0))*2.-1.;
}

// 自然の流れの方向を曲げ、橋脚の上流側は淀み、下流側には交互に渦が離れるようにする。
vec2 wake(vec2 p, float time, inout vec2 velocity) {
    vec2 mask=vec2(.0);
    for (int i=0;i<uFootingCount;i++) {
        vec4 obj=uFootings[i];
        vec2 d=p-obj.xy;
        float d2=dot(d,d);
        if (d2>484.) continue;
        vec2 crossAxis=vec2(-obj.w,obj.z);
        vec2 along=normalize(velocity+vec2(.001,-.002));
        vec2 side=vec2(-along.y,along.x);
        float down=dot(d,along), across=dot(d,side);
        vec2 box=abs(vec2(dot(d,obj.zw),dot(d,crossAxis)))-vec2(1.195,1.715);
        float edge=length(max(box,vec2(.0)))+min(.0,max(box.x,box.y));
        vec2 outward=normalize(d+vec2(.001,.0));
        float influence=clamp(2.01/max(.001,d2),.0,1.)*(1.-smoothstep(4.,8.,abs(across)));
        float strength=length(velocity);
        velocity+=influence*(velocity-2.*outward*dot(outward,velocity));
        float trail=max(.0,down);
        float phase=down*1.42-time*(1.39+.26*strength)+dot(obj.xy,vec2(.27,.62));
        float radius=1.46+.13*trail;
        float wobble=.47*sin(phase)*smoothstep(.0,3.,trail);
        float x=across-wobble;
        float wake=smoothstep(.51,2.87,down)*(1.-smoothstep(6.,20.,down));
        float eddy=wake*exp2(-x*x/(radius*radius));
        velocity+=strength*eddy*(side*.35*cos(phase)-.48*along);
        float front=(1.-smoothstep(.0,1.04,max(.0,edge)))*(.75-.22*dot(outward,along));
        float stripe=abs(abs(x)-1.16-.132*trail);
        float line=wake*exp2(-2.28*stripe*stripe)*(.58+.35*sin(phase+sign(x)*1.57));
        mask=max(mask,vec2(front,max(line,.45*eddy)));
    }
    return mask;
}

// 絶対位置を流れの向きで回さず、移流の位相を交互に混ぜる。
vec4 riverPattern(vec2 p, vec2 dx, vec2 dy, vec2 velocity, float time) {
    float a=fract(time/5.84), b=fract(a+.5);
    vec4 a0=wave(p-velocity*(a-.5)*5.84,dx,dy,14.,time);
    vec4 a1=wave(p-velocity*(b-.5)*5.84+vec2(6.57,5.81),dx,dy,14.,time);
    float t=smoothstep(.0,1.,abs(2.*a-1.));
    return mix(a0,a1,t)*inversesqrt(t*t+(1.-t)*(1.-t));
}
vec2 swellGain(float speed) {
    return vec2(.044+.047*speed, .018+.132*speed)*uWaveGain;
}
"""


VERTEX = FIELD + """
layout(location=10) in vec4 aWater0;
layout(location=11) in vec4 aWater1;
layout(location=12) in vec4 aWater2;
uniform bool uWavePatch;
uniform vec4 uWaveEye, uMatB;
uniform float uSnow, uRain;
uniform vec4 uSnowOpt2;
uniform sampler2D uFlowMap;
void placeWave() {
    // aPos は三角形上の重心座標。区画の境界や汀線は大きな面と同じ位置に保つ。
    vec4 point=aWater0*aPos.x+aWater1*aPos.y+aWater2*aPos.z;
    vec3 p=point.xyz;
    vec2 uv=vec2(p.x-uMatB.x,uMatB.w+p.z)/(uMatB.zw-uMatB.xy);
    vec4 flow=textureLod(uFlowMap,uv,.0);
    float speed=flow.a, running=smoothstep(.055,.34,speed);
    float range=length(p-uWaveEye.xyz);
    float fade=1.-smoothstep(.54*uWaveEye.w,uWaveEye.w,range);
    float freeze=smoothstep(.03,.84,uSnow)*uSnowOpt2.z*(1.-smoothstep(.12,.44,speed));
    fade*=smoothstep(.0,1.,point.w)*(1.-freeze);
    vec2 tangent=normalize(vec2(flow.r*2.-1.,1.-flow.g*2.)+1.e-4);
    vec2 velocity=tangent*(.19+.89*speed)*running;
    vec2 disturbance=vec2(.0);
    if (running>.0) disturbance=wake(p.xz,uTime,velocity);
    vec2 dx=vec2(.145,.0), dy=vec2(.0,.145);
    float swell=wave(p.xz,dx,dy,29.6,uTime).b;
    float current=riverPattern(p.xz,dx,dy,velocity,uTime).b;
    vec2 gain=swellGain(speed);
    float level=(swell*gain.x*(29.6/14.)+current*gain.y)*uHeightScale;
    level+=uWaveGain*(.021*disturbance.x+.009*disturbance.y);
    p.y+=fade*level*(.54+.25*running+.67*uRain);
    vec3 n=normalize(cross(aWater1.xyz-aWater0.xyz,aWater2.xyz-aWater0.xyz));
    if (n.y < .0) n=-n;
    vPos=p; vNor=n; vUv=uv;
    vCol=vec4(1.); vFeat=.0; vMat=vec4(.12,.02,.0,1.);
    vSky=vec4(.0,.0,.0,1.);
    vLight=uLightVP*vec4(p+n*uNormalBias,1.);
    gl_Position=uVP*vec4(p,1.);
}
"""

def group_surface(mesh):
    """地形の描画順を区画内だけで分ける。移動や地物選択が見る元の頂点・三角形はそのまま。"""
    mask = mesh.pop("pond_mask", None)
    if mask is None or mesh.get("cells") is None or not mask.any():
        return mesh["idx"], None
    m = np.pad(mask,1)
    inner = np.logical_and.reduce([m[i:i+mask.shape[0],j:j+mask.shape[1]]
                                   for i in range(3) for j in range(3)])
    points = mesh["pos"]
    tri = mesh["idx"].reshape(-1,3)
    strength = np.zeros(len(points),"u1")
    strength[:mask.size] = mask.ravel().astype("u1")+inner.ravel()
    wet = np.flatnonzero((strength[tri[:,0]]>0) & (strength[tri[:,1]]>0) & (strength[tri[:,2]]>0))
    if not len(wet) or len(wet)>180_000:
        return mesh["idx"], None
    # 周囲の全ての格子点が水にある頂点だけを上下させる。岸辺の細かい三角形との間に隙間を作らない。
    wet = wet[(strength[tri[wet]]>1).any(axis=1)]
    if not len(wet):
        return mesh["idx"], None
    start,count = (a//3 for a in mesh["cells"][:2])
    cells = np.searchsorted(start,wet,side="right")-1
    wet_mask = np.zeros(len(tri),bool)
    wet_mask[wet] = True
    order = tri.copy()
    batches,vertices,centers = [],[],[]
    for cell in np.unique(cells):
        begin = start[cell]
        end = begin+count[cell]
        select = wet_mask[begin:end]
        indices = tri[begin:end][select]
        first = end-len(indices)
        order[begin:first] = tri[begin:end][~select]
        pos = points[indices]
        group = np.floor(pos[:,0,::2]/16.).astype("i4")
        ids = np.lexsort((group[:,0],group[:,1]))
        indices,group,pos = indices[ids],group[ids],pos[ids]
        order[first:end] = indices
        split = np.r_[0,np.flatnonzero((group[1:]!=group[:-1]).any(axis=1))+1,len(indices)]
        for a,b in zip(split[:-1],split[1:]):
            xyz = pos[a:b]
            v = np.empty((b-a,3,4),"f4")
            v[:,:,:3] = xyz
            v[:,:,3] = strength[indices[a:b]]-1
            batches.append(((first+int(a))*3,(first+int(b))*3))
            vertices.append(v)
            centers.append((xyz.min(axis=(0,1))+xyz.max(axis=(0,1)))*.5)
    return order.ravel(), (np.array(batches),vertices,np.asarray(centers))


def subtract(runs, holes):
    """昇順の描画範囲から、近くで水面の詳細版を描く部分だけ引く。"""
    j = 0
    for start, count in runs:
        end = start+count
        while j<len(holes) and holes[j][1]<=start:
            j+=1
        while j<len(holes) and holes[j][0]<end:
            a,b = holes[j]
            if a>start:
                yield start,int(a-start)
            start = max(start, int(b))
            if b>end:  # 次の描画範囲まで続いている場合は同じ区間を残す。
                break
            j+=1
        if start<end:
            yield start,end-start


class Patches:
    """カメラ近くの水面にだけ、波の長さより細かな格子を張る。"""
    def __init__(self, batches):
        self.ranges,self.vertices,self.centers = batches
        self.key = self.vao = None
        self.lod = None
        self.objects = []
        self.count = 0

    def release(self):
        for obj in self.objects[::-1]:
            obj.release()
        self.objects.clear()
        self.vao = None
        self.key = None

    def begin(self, r, eye, part, total, split):
        # 視点を 4 m 刻みで追跡。区画の対角線の半分と原点の丸め量を含めて余分に描く。
        radius = (0.,21.,32.,41.,49.)[r.quality]
        key = (r.quality,*np.rint(eye*.25))
        if self.key != key:
            d = self.centers-np.asarray(key[1:])*4.
            near = np.flatnonzero(np.einsum("ij,ij->i",d,d) < (radius+20.)**2)
            self.count = 0
            if len(near):
                items = np.concatenate([self.vertices[i] for i in near])
                if self.vao is None or self.lod != r.quality:
                    self.release()
                    self.lod = r.quality
                    weights,pattern = split((1,12,16,20,24)[r.quality])
                    ctx = r.ctx
                    v,idx = ctx.buffer(weights),ctx.buffer(pattern)
                    self.data = ctx.buffer(reserve=max(items.nbytes,262144),dynamic=True)
                    self.vao = ctx.vertex_array(r.prog_main,[
                        (v,"3f","aPos"),
                        (self.data,"4f 4f 4f /i","aWater0","aWater1","aWater2")],idx)
                    self.objects.extend((v,idx,self.data,self.vao))
                if self.data.size<items.nbytes:
                    self.data.orphan(items.nbytes)
                self.data.write(items)
                self.count = len(items)
                self.holes = self.ranges[near].tolist()
            self.key = key
        if not self.count:
            return part
        r.prog_main["uWaveEye"].value = tuple(eye)+(radius,)
        return subtract(part if part is not None else [(0,total)],self.holes)

    def draw(self, p):
        if self.count:
            p["uWavePatch"].value = True
            self.vao.render(instances=self.count)
            p["uWavePatch"].value = False

