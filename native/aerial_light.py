"""札幌の空気中の散乱光。平行光と近くの灯具の影を半解像度で積分する。"""

import numpy as np
import moderngl

import shaders
import sky_shaders


BEAMS = """#version 330 core
in vec2 vUv;
uniform sampler2D uDepth;
uniform sampler2DShadow uShadow, uNear, uLights;
uniform mat4 uShadowVP, uNearVP, uLampVP[16];
uniform mat3 uViewRay;
uniform vec2 uNF;
uniform vec3 uCam, uKey, uKeyCol;
uniform vec4 uLamp[48];
uniform float uNearFade, uLocal, uScatter;
uniform int uCount, uSteps;
out vec4 o;
""" + sky_shaders.LOOKUP + """
float sunlight(vec3 x) {
    vec3 q = (uShadowVP*vec4(x,1.)).xyz;
    float edge = max(max(abs(q.x),abs(q.y)),abs(q.z));
    if (edge >= 1.) return 1.;
    float vis = textureLod(uShadow,q*.5+.5,0.);
    vis = mix(vis,1.,smoothstep(.91,1.,edge));
    if (uNearFade > .0) {
        vec3 p = (uNearVP*vec4(x,1.)).xyz;
        float z = max(max(abs(p.x),abs(p.y)),abs(p.z));
        if (z < 1.) {
            float detail = textureLod(uNear,p*.5+.5,0.);
            vis = mix(vis,detail,(1.-smoothstep(.86,1.,z))*uNearFade);
        }
    }
    return vis;
}
vec3 sunBeam(vec3 ray, float end, float jitter) {
    float mu = clamp(dot(ray,uKey),.0,1.);
    float factor = .071 + .17*pow(mu,4.) + .55*pow(mu,21.) + .54*pow(mu,83.);
    float result = .0;
    float reach = min(178.,end);
    vec3 beam = uKey*(1550.-uCam.y)/max(.047,uKey.y);
    float clouds = dome(uKey).a;
    float farClouds = dome(normalize(beam+ray*reach)).a;
    for (int j=0; j<64; j++) {
        if (j >= uSteps) break;
        float t = (float(j)+jitter)/float(uSteps);
        float dist = t * (.5 + .5*t) * reach;
        float ds = (.5+t)*reach/float(uSteps);
        vec3 p = uCam+ray*dist;
        float light = sunlight(p);
        // 地面に近いほど空気に靄が多い。上空では光の帯を薄くする。
        float density = exp(-.017*dist-.011*max(.0,p.y-6.));
        result += light * mix(clouds,farClouds,t) * ds * density;
    }
    return uKeyCol * result * factor * uScatter;
}

// 視線と光源の距離の逆二乗を、角度を等間隔に取る変数変換で積分する。
// 発光体を間近から見ても、均等距離のサンプリングによる帯やちらつきを抑えられる。
vec3 beam(int i, vec3 ray, float end, float jitter) {
    vec4 info = uLamp[3*i];
    vec3 relative = info.xyz-uCam;
    float middle = dot(relative,ray);
    if (middle < -info.w || middle-info.w > end) return vec3(.0);
    float h2 = max(.0,dot(relative,relative)-middle*middle);
    float delta = info.w*info.w-h2;
    if (delta < .0001) return vec3(.0);
    float h = sqrt(h2+.56);
    float t0 = atan(max(-sqrt(delta),-middle)/h);
    float t1 = atan(min(sqrt(delta),end-middle)/h);
    if (t1 <= t0) return vec3(.0);
    vec4 source = uLamp[3*i+1];
    vec4 aim = uLamp[3*i+2];
    int slot = int(aim.w);
    int kind = int(source.w);
    int steps = uSteps > 30 ? 11 : 7;
    float result = .0;
    vec2 center = (vec2(slot % 4,slot / 4)+.5)*.25;
    for (int j=0; j<11; j++) {
        if (j >= steps) break;
        float a = mix(t0,t1,(float(j)+jitter)/float(steps));
        float d = h*tan(a);
        vec3 pos = uCam + ray*(middle+d);
        vec3 toLight = info.xyz-pos;
        vec3 w = toLight*inversesqrt(max(.0001,h2+d*d));
        float profile;
        if (kind == 4) {
            // ヘッドライトは薄く下向きに。光源に向かって見ると前方散乱が強い。
            profile = smoothstep(.829,.984,dot(-w,aim.xyz)) * smoothstep(-.02,.044,w.y);
            profile *= (1.-.85*smoothstep(.156,.61,w.y)) * 1.76;
        } else if (kind == 2) {
            profile = smoothstep(-.23,.42,w.y);
        } else {
            profile = smoothstep(.113,.70,w.y);
            if (kind == 6) profile *= 1.-smoothstep(5.97,6.74,toLight.y);
        }
        if (profile <= .0) continue;
        vec4 q = uLampVP[slot]*vec4(pos,1.);
        if (q.w < .29) continue;
        vec3 p = q.xyz/q.w;
        if (max(abs(p.x),abs(p.y)) > .998 || p.z >= 1.) continue;
        float light = textureLod(uLights,vec3(center+p.xy*.125,p.z*.5+.50002),.0);
        float phase = .54+1.46*pow(max(.0,dot(w,ray)),4.);
        float attenuation = 1.-(h2+d*d)/(info.w*info.w);
        result += light * profile * phase * attenuation*attenuation;
    }
    float fade = 1.-smoothstep(42.,63.,length(relative));
    return source.rgb * (result*(t1-t0)*fade/(float(steps)*h));
}

void main() {
    float depth = textureLod(uDepth,vUv,0.).r;
    float z = uNF.x*uNF.y / (uNF.y-depth*(uNF.y-uNF.x));
    vec3 r = uViewRay*vec3(2.*vUv-1.,1.);
    float end = min(226., z*length(r));
    vec3 ray = normalize(r);
    float noise = fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    vec3 day = uScatter > .0 ? sunBeam(ray,end,noise) : vec3(.0);
    vec3 local = vec3(.0);
    for (int i=0; i<16; i++) {
        if (i >= uCount) break;
        local += beam(i,ray,end,fract(noise+float(i)*.618));
    }
    local *= uLocal;
    o = vec4(day + local / (1.+local*2.1),log2(1.+min(226.,z)));
}
"""


class Aerial:
    def __init__(self, ctx):
        self.p = ctx.program(vertex_shader=shaders.postVS, fragment_shader=BEAMS)
        self.vao = ctx.vertex_array(self.p, [])
        self.lamps = np.zeros((16,12),dtype="f4")

    def release(self):
        self.vao.release()
        self.p.release()

    def draw(self, r, sun):
        """解決済みの深度まで。半分の解像度で描き、合成時に奥行きも参照して縁を保つ。"""
        p = self.p
        shade = r.shader
        eye = r.cam["eye"]
        wx = r.wx
        night = float(r.night_t)
        occ = wx["oc"]
        scatter = .00331 * (1.-occ)**1.4 * max(.0,min(1.,(.06+float(sun["dir"][1]))*9.))
        scatter *= min(1.,max(.0,(328.-float(eye[1]))/166.))
        scatter *= (1.-.61*night)
        if scatter < .00008 or max(sun["col"]) < .012:
            scatter = .0
        lamps = r.lights
        count = 0
        if night > .0 and r.layer_visible.get(11, True) and lamps is not None and lamps.fbo is not None:
            ids = lamps.shadows[lamps.shadows >= 0]
            count = len(ids)
            self.lamps[:count] = lamps.points[ids]
        if scatter == .0 and count == 0:
            return False

        p["uDepth"].value = 0
        p["uShadow"].value = 1
        p["uNear"].value = 2
        p["uLights"].value = 3
        r.targets["rays"][1].use()
        r.targets["depth_tex"].use(0)
        r.shadow_tex.use(1)
        r.atmosphere.bind(p)
        p["uShadowVP"].write(np.ascontiguousarray(r.light_vp.T,dtype="f4"))
        near = r.detail_shadow
        p["uNearFade"].value = near.fade if near is not None else .0
        if near is not None:
            p["uNearVP"].write(np.ascontiguousarray(near.vp.T,dtype="f4"))
            near.tex.use(2)
        p["uCount"].value = count
        if count:
            lamps.depth.use(3)
            p["uLampVP"].write(lamps.vp)
            p["uLamp"].write(self.lamps)
        inv = np.linalg.inv(r.cam["vp"][[0,1,3],:3])
        p["uViewRay"].write(np.ascontiguousarray(inv.T,dtype="f4"))
        p["uCam"].value = tuple(eye)
        p["uNF"].value = (r.cam["near"],r.cam["far"])
        p["uKey"].value = tuple(sun["dir"])
        p["uKeyCol"].value = tuple(sun["col"])
        p["uLocal"].value = night*(.00123+.00431*wx["rain"]+.00504*wx["fall"])
        p["uScatter"].value = scatter * (1. if shade == 4 else .86)
        p["uSteps"].value = (14,18,26,32,39)[r.quality]+(12 if shade == 4 else 0)
        self.vao.render(moderngl.TRIANGLES,vertices=3)
        return True
