"""札幌の空の流星群。放射点と地心速度は IMO 2026 Meteor Shower Calendar の極大時。
https://www.imo.net/files/meteor-shower/cal2026.pdf

流星ひとつずつの発光位置・長さ・色は演出。実際の出現予報ではない。
短い鑑賞時間でも見られるよう、出現間隔だけを圧縮している。
"""
from functools import lru_cache
import math

import moderngl
import numpy as np

import sky_shaders

# 赤経、赤緯（度）、速さ（km/s）
SHOWERS = {"perseid": (48., 58., 59.), "geminid": (112., 33., 35.)}
PERIOD = 149.
RADIUS = 6371.


def velocity(name, rotation):
    """恒星と同じ座標変換。飛行方向は放射点の反対向き。"""
    ra, dec, speed = SHOWERS[name]
    a, d = math.radians(ra), math.radians(dec)
    source = [math.cos(d)*math.cos(a),math.cos(d)*math.sin(a),math.sin(d)]
    return -speed*(rotation @ source)


@lru_cache(maxsize=1)
def events():
    """仰角と方位を全天に分布させ、地球の上空約 110 km の発光開始点を求める。"""
    rng = np.random.default_rng(73013)
    count = 301
    az = rng.uniform(-np.pi,np.pi,count)
    sine = rng.uniform(.173,1.,count)
    cosine = np.sqrt(1.-sine*sine)
    y = rng.uniform(104.,119.,count)
    r = np.sqrt((RADIUS*sine)**2+y*(2.*RADIUS+y))-RADIUS*sine
    start = np.cumsum(rng.uniform(.16,1.,count))
    start = start*(PERIOD/start[-1])
    path = rng.uniform(13.,37.,count)
    power = .31+1.57*rng.random(count)**2.
    seed = rng.random(count)
    table = np.column_stack((r*cosine*np.cos(az),r*sine,r*cosine*np.sin(az),
                             start,path,power,seed)).astype("f4")
    table.flags.writeable = False
    return table


# 線分の端は視錐台の前側で切る。頭の光と尾の幅の余白は画面のピクセル数で測る。
VERTEX = """#version 330 core
in vec3 aPos;
in vec4 aFlight;
uniform mat3 uProject;
uniform vec3 uVelocity;
uniform vec2 uSize;
uniform float uTime, uScale;
flat out vec4 vState;
flat out vec3 vLight;
noperspective out vec2 vLocal;
void main() {
    gl_Position=vec4(2.,2.,2.,1.);
    float age=mod(uTime-aFlight.x+149.,149.);
    float life=aFlight.y/length(uVelocity);
    float wake=.41+.26*aFlight.w+.16*aFlight.z;
    if (age > life+wake) return;
    float head=min(life,age);
    float tail=max(.0,age-wake);
    float height=length(aPos+uVelocity*head+vec3(.0,6371.,.0))-6371.;
    if (height<60.) return;
    vec3 a=uProject*(aPos+uVelocity*head);
    vec3 b=uProject*(aPos+uVelocity*tail);
    float cut=1.;
    if (a.z<.5 && b.z<.5) return;
    if (a.z<.5) {
        float f=(.5-a.z)/(b.z-a.z);
        a=mix(a,b,f);
        head=mix(head,tail,f);
        cut=.0;
    }
    if (b.z<.5) {
        float f=(.5-b.z)/(a.z-b.z);
        b=mix(b,a,f);
        tail=mix(tail,head,f);
    }
    vec2 first=.5*uSize*(a.xy/a.z+1.);
    vec2 span=.5*uSize*(b.xy/b.z-a.xy/a.z);
    float width=length(span);
    if (width<.05) return;
    vec2 along=span/width, side=vec2(-along.y,along.x);
    float pad=13.*uScale;
    vec2 coord=vec2(float(gl_VertexID&1),float(gl_VertexID>>1));
    vec2 local=vec2(mix(-pad,width+pad,coord.x),pad*(coord.y*2.-1.));
    vec2 screen=first+local.x*along+local.y*side;
    gl_Position=vec4(2.*screen/uSize-1.,.0,1.);
    vLocal=local/uScale;
    vState=vec4(width/uScale,head/life,tail/life,life/wake);
    float flux=aFlight.z*min(1.,171./length(aPos))*smoothstep(60.,78.,height);
    vLight=vec3(flux*(1.-smoothstep(life,life+wake,age)),aFlight.w,cut);
}
"""

FRAGMENT = """#version 330 core
uniform mat3 uInverse;
uniform vec2 uSize;
uniform float uStrength;
flat in vec4 vState;
flat in vec3 vLight;
noperspective in vec2 vLocal;
out vec4 o;
""" + sky_shaders.LOOKUP + """
void main() {
    vec3 d=normalize(uInverse*vec3(2.*gl_FragCoord.xy/uSize-1.,1.));
    float a=dome(d).a*smoothstep(.03,.32,d.y);
    if (a<.003) discard;
    float t=clamp(vLocal.x/vState.x,.0,1.);
    float stage=mix(vState.y,vState.z,t);
    float decay=(vState.y-stage)*vState.w;
    float envelope=smoothstep(.0,.17,stage)*(1.-smoothstep(.78,1.,stage));
    float spark=.71+.56*exp(-162.*(stage-.68)*(stage-.68))+.11*sin(stage*66.);
    float impact=length(vLocal);
    float r=length(vec2(vLocal.x-t*vState.x,vLocal.y));
    float width=.73+.83*decay;
    float trail=exp(-r*r/(width*width))+.133*exp(-r*.61);
    float glow=1.49*exp(-impact*impact*.73)+.35*exp(-impact*.39);
    float trace=exp(-decay*3.14)*(1.-smoothstep(.66,1.,decay));
    vec3 tint=mix(vec3(.59,.923,1.),vec3(.64,1.,.72),vLight.y);
    tint=mix(tint,vec3(1.,.594,.272),smoothstep(.04,.60,decay));
    vec3 light=glow*vLight.z*vec3(1.16,1.12,1.)+tint*trail*trace;
    o=vec4(light*(uStrength*a*vLight.x*envelope*spark),.0);
}
"""


class Shower:
    def __init__(self, ctx):
        self.program = ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
        self.buffer = ctx.buffer(events())
        self.vao = ctx.vertex_array(self.program,[(self.buffer,"3f 4f /i","aPos","aFlight")])

    def draw(self, sky, cam, h, strength):
        sun = sky.sun
        v = velocity(sky.effect,sun["stars"])
        if v[1] >= .0:
            return
        dark = min(1.,max(.0,(-float(sun["sun"][1])-.032)*9.))
        if not dark:
            return
        p = self.program
        sky.bind(p)
        p["uVelocity"].value = tuple(v)
        p["uTime"].value = sky.tick % PERIOD
        p["uScale"].value = min(4.2,max(.968,(h/726.)**.86))
        p["uSize"].value = sky.ctx.viewport[2:]
        p["uStrength"].value = strength*dark*min(1.,-v[1]*.25)
        axes = cam["vp"][[0,1,3],:3]
        for name,matrix in (("uProject",axes),("uInverse",np.linalg.inv(axes))):
            p[name].write(np.ascontiguousarray(matrix.T,"f4"))
        self.vao.render(moderngl.TRIANGLE_STRIP,vertices=4,instances=len(events()))

    def release(self):
        self.vao.release()
        self.buffer.release()
        self.program.release()
