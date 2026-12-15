"""札幌の雨と雪。真上から見た地図の表面で粒を止め、雨の着地点から水滴を跳ね返す。"""
from math import tan

import moderngl
import numpy as np

import night_lights


def active(wx):
    return max(wx["wet"], wx["rain"], wx["fall"], wx["cover"]) > .01


def bind(r, p, on):
    p["uShelter"].value = 3
    sky = r.precipitation
    if on and r.quality > 0 and sky is not None and active(r.wx):
        sky.depth.use(location=3)
        p["uRoof"].value = sky.coords
    else:
        p["uRoof"].value = (.0,.0,.0,.0)


# 立体交差や建物の庇の下には直接降らない。表の縁では変化をなだらかにする。
SHELTER = """
uniform sampler2D uShelter;
uniform vec4 uRoof;
float roofY(vec2 xz) {
    vec2 uv = (xz-uRoof.xz)*uRoof.w+.5;
    float z = textureLod(uShelter,uv,0.).r;
    return uRoof.y+(.5-z)*768.;
}
float outsideRoof(vec3 p, vec3 n) {
    if (uRoof.w==.0) return 1.;
    float k = 1.-smoothstep(.30,.46,length(p.xz-uRoof.xz)*uRoof.w);
    if (k <= .0) return 1.;
    vec2 q=p.xz+n.xz*.167;
    float sheltered = smoothstep(.09,.29,roofY(q)-p.y);
    if (sheltered>.0) {
        vec2 delta=vec2(.091,.062);
        float a = roofY(q+delta);
        float b = roofY(q-delta);
        float c = roofY(q+vec2(-delta.y,delta.x));
        float d = roofY(q+vec2(delta.y,-delta.x));
        sheltered *= .35+.1625*dot(smoothstep(vec4(.09),vec4(.29),vec4(a,b,c,d)-p.y),vec4(1.));
    }
    return 1.-k*sheltered;
}
"""

# 主画面と反射像の波紋、降る粒、跳ねる粒は同じ乱数と時刻から座標を復元する。
DROPS = """
float wHash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float rainFreq(int k) { return k==0 ? 2.17 : 3.64; }
float rainPhase(vec2 cell, float tick, out float rate) {
    float h=wHash(cell+.37);
    rate=.91+.53*h;
    return tick*rate+h*7.;
}
vec2 rainImpact(vec2 cell, float index) {
    vec2 id=cell+mod(index,41.)*vec2(5.,9.);
    return .324+.352*vec2(wHash(id+1.1),wHash(id+2.3));
}
"""

_VERTEX = """#version 330 core
uniform vec3 uCam, uRight, uUp;
uniform mat4 uVP;
uniform float uPixel, uTime, uAmount;
uniform int uPass, uWidth;
out vec2 vQ;
out vec3 vPos;
out vec4 vLight;
""" + SHELTER + DROPS + """
void main() {
    int id=gl_VertexID/6, i=gl_VertexID%6;
    vec2 q=vec2((i==1||i==2||i==4)?1.:0., (i==2||i==4||i==5)?1.:0.)-.5;
    gl_Position=vec4(2.,2.,2.,1.);
    float f=float(id);
    vec2 key=vec2(float(id%253),float(id/253));
    float rnd=wHash(key+.132);
    vec3 vel, p;
    float gain=1., radius=1., tumble=.0, stretch=1.;
    bool snow=uPass==1;
    bool splash=uPass>=4;
    if (uPass<2) {
        // 遠方の雨と雪はカメラの周囲で循環させ、境界に近づく前に消す。
        // 雪は大きく見える手前の層と、街灯の奥まで続く細かな粒を同時に降らせる。
        // 同じ体積の中でも密度にむらをつけ、ひとまとまりの風で流す。
        float box=snow ? (id%7==3 ? 19. : 46.) : 53.;
        vec3 seed=vec3(wHash(key+8.12),wHash(key+.94),wHash(key+5.18))*box;
        vel=snow ? vec3(.726,-(.67+.97*rnd),.31) : vec3(1.41,-(7.6+3.46*rnd),.643);
        vec3 rel=seed+vel*uTime-uCam;
        if (snow) {
            float phase=uTime*(.79+rnd*.69)+6.28*wHash(key+14.);
            vec2 wave=vec2(sin(phase),cos(phase*1.36+f));
            float gust=sin(.69*uTime-.148*seed.y+sin(.55*uTime+seed.z*.31));
            rel.xz += wave*(.12+.13*rnd) + vec2(.43,.27)*sin(phase*.33+seed.y)+vec2(.41,-.26)*gust;
            rel.y += .063*sin(phase*1.73);
            tumble=phase*2.1;
            stretch=.83+.17*cos(phase*3.);
        }
        rel=mod(rel+box*.5,box)-box*.5;
        p=rel+uCam;
        float dist=length(rel);
        gain=(1.-smoothstep(box*.36,box*.5,dist));
        if (!snow) gain*=.69+.31*smoothstep(4.,9.,dist);
        if (gain<=.001 || p.y<roofY(p.xz)) return;
    } else {
        // 与えられた一滴が波紋に変わる時刻から逆算して、風を受けて落ちてくる軌跡を求める。
        int k = (uPass-2) & 1;
        int index = splash ? id/3 : id;
        float freq=rainFreq(k);
        vec2 shift=vec2(17.3*float(k));
        vec2 cell=floor(uCam.xz*freq+shift)+vec2(index%uWidth,index/uWidth)-float(uWidth/2);
        float rate;
        float clock=rainPhase(cell,uTime,rate);
        float cycle=floor(clock)+(splash ? .0 : 1.);
        float dt=(clock-cycle)/rate;
        if (splash && dt>.16) return;
        vec2 xz=(cell+rainImpact(cell,cycle)-shift)/freq;
        float h=roofY(xz);
        if (abs(h-uCam.y)>19.) return;
        p=vec3(xz.x,h,xz.y);
        rnd=wHash(cell+mod(cycle,173.)+.363);
        if (splash) {
            float a=6.28318*(rnd+float(id%3)*.382);
            vec2 offset=vec2(cos(a),sin(a));
            float impulse=.33+.45*wHash(cell+float(id%3)+.873);
            float speed=.16+rnd*.32;
            float height=dt*(impulse-4.905*dt);
            if (height<.0) return;
            p.xz+=offset*speed*dt;
            p.y+=height+.008;
            vel=vec3(offset.x*speed,impulse-9.81*dt,offset.y*speed);
            gain=.82*(1.-smoothstep(.08,.16,dt))*(1.-smoothstep(4.5,10.,distance(p,uCam)));
        } else {
            vel=vec3(1.56,-(7.7+3.1*rnd),.73);
            p+=dt*vel;
            if (p.y+.035 < roofY(p.xz)) return;
            gain=(.35+.36*rnd)*smoothstep(-1.,-.76,dt*rate)*(1.-smoothstep(9.,14.,length(p.xz-uCam.xz)));
        }
    }
    vec3 rel=p-uCam;
    float d=length(rel);
    gain*=smoothstep(.21,snow ? 1.22 : .91,d);
    if (gain<=.001) return;
    float px=max(.0001,d*uPixel);
    vec3 pos;
    if (snow) {
        float diameter=.018+.035*rnd*rnd;
        float blur=1.-smoothstep(.42,2.31,d);
        radius=max(diameter,px*2.04)*(1.+1.22*blur);
        float exposure=.84+.16*sin(tumble*.79);
        gain*=min(1.,diameter/radius+.25)*exposure*(1.-.68*blur);
        pos=p+(q.x*uRight+q.y*uUp*stretch)*radius;
        pos-=vel*q.y*.0039;
    } else {
        vec3 side=normalize(cross(vel,rel)+1.e-6);
        float width=splash ? .006+.006*rnd : .0032+.0012*rnd;
        radius=max(width,px*1.28);
        float speed=splash ? .021 : .025+.008*rnd;
        pos=p+vel*q.y*speed+side*q.x*radius;
        gain*=min(1.,width/radius+.14);
    }
    vPos=pos;
    vQ=q*2.;
    vLight=vec4(gain,rnd,tumble,radius/px);
    gl_Position=uVP*vec4(pos,1.);
}
"""

_FRAGMENT = """#version 330 core
uniform vec3 uCam, uTint;
uniform float uNight, uAmount;
uniform int uPass;
in vec2 vQ;
in vec3 vPos;
in vec4 vLight;
out vec4 o;
""" + night_lights.LIGHTING + """
void main() {
    vec2 q=vQ;
    bool snow=uPass==1, splash=uPass>=4;
    float alpha=vLight.x;
    if (snow) {
        float radius=length(q);
        float angle=abs(q.x)+abs(q.y)<.0001 ? .0 : atan(q.y,q.x);
        float arms=.5+.5*cos(6.*angle+vLight.z);
        float pattern=smoothstep(.28,.93,arms);
        float edge=mix(1.,.67+.30*pattern,smoothstep(3.,9.,vLight.w));
        alpha*=1.-smoothstep(.29*edge,edge,radius);
    } else {
        alpha*=(1.-smoothstep(.06,1.,abs(q.x)))*(1.-smoothstep(.22,1.,abs(q.y+.04)));
        if (!splash) alpha*=.45+.24*(q.y+.5);
    }
    if (alpha<=.004) discard;
    vec3 col=uTint;
    if (uNight>.0) {
        vec3 v=uCam-vPos;
        float d=length(v);
        vec3 direct,glint;
        localLights(vPos,vec3(.0,1.,.0),v/max(.001,d),d,.45,.0,.0,1.,direct,glint);
        vec3 light=sqrt(direct);
        float strength=snow ? 1.46 : splash ? 1.16 : 1.46;
        col+=light*(strength*uNight/(1.+.32*length(light)));
        if (snow) col+=vec3(.024,.071,.13)*uNight;
    }
    o=vec4(col,alpha*uAmount);
}
"""


class Weather:
    def __init__(self, ctx):
        self.coords = self.key = None
        self.depth = ctx.depth_texture((1024,1024))
        self.depth.compare_func = ""
        self.depth.repeat_x = self.depth.repeat_y = False
        self.depth.filter = moderngl.NEAREST,moderngl.NEAREST
        self.fbo = ctx.framebuffer(depth_attachment=self.depth)
        self.p = ctx.program(vertex_shader=_VERTEX,fragment_shader=_FRAGMENT)
        self.vao = ctx.vertex_array(self.p,[])

    def release(self):
        for item in (self.vao, self.p, self.fbo, self.depth):
            item.release()

    def update(self, r, eye):
        # 深度 1 画素 = 9.375 cm。原点を 128 画素刻みで移し、歩いても格子が揺れないようにする。
        x, y, z = (float(round(a/d)*d) for a,d in zip(eye,(12.,128.,12.)))
        key = x,y,z,tuple(r.layer_visible.items()),r.quality
        if self.key == key:
            return
        self.coords = (x,y,z,1./96.)
        vp = np.array([[1.,0.,0.,-x],[0.,0.,1.,-z],[0.,-1.,0.,y],[0.,0.,0.,1.]])
        vp[:2] /= 48.
        vp[2] /= 384.
        r._draw_shadow(vp, self.fbo, 0, True, roof=True)
        self.key = key

    def draw(self, r, cam, right, up, height, kind, amt, col):
        p = self.p
        bind(r,p,True)
        night_lights.bind(r,p,True)
        p["uVP"].write(np.asarray(cam["vp"].T,dtype="f4",order="C").tobytes())
        p["uCam"].value = tuple(cam["eye"])
        p["uRight"].value = tuple(right)
        p["uUp"].value = tuple(up)
        p["uTime"].value = r.tick
        p["uNight"].value = r.night_t
        p["uTint"].value = tuple(col)
        p["uAmount"].value = float(amt)
        p["uPixel"].value = float(2*tan(r.fov/2)/max(height,1))
        p["uPass"].value = int(kind)
        count = 62000 if kind>.5 else 41000
        self.vao.render(moderngl.TRIANGLES,vertices=int(count*r.q["precip"])*6)
        if kind<.5:
            for k,width in enumerate((65,105)):
                p["uWidth"].value = width
                p["uPass"].value = 2+k
                self.vao.render(moderngl.TRIANGLES,vertices=width*width*6)
                p["uPass"].value = 4+k
                self.vao.render(moderngl.TRIANGLES,vertices=width*width*3*6)
