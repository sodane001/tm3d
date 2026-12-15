"""札幌の近くの芝、汀のスゲ・小石。実際に描く地形・舗装を真上から測り、立体の根元を合わせる。"""

import math

import moderngl
import numpy as np

import shadow_detail
import seasons


_MAP_VS = """#version 330 core
in vec3 aPos;
in vec4 aCol, aSky;
uniform int uLayer;
uniform vec3 uMap;
out vec3 p;
out float kind, sky;
void main() {
    p = aPos;
    kind = aCol.w*255.;
    sky = aSky.w;
    // 薄い舗装を地形のすぐ上に置く。実際の標高は p.y のまま記録。
    float y = p.y + (uLayer == 12 ? .032 : .0);
    gl_Position = vec4((p.xz-uMap.xy)/uMap.z, -y/1000., 1.);
}
"""
_MAP_FS = """#version 330 core
in vec3 p;
in float kind, sky;
uniform int uLayer;
uniform bool uHasLight, uHasShore;
uniform sampler2D uMaterial, uShore;
uniform vec4 uBounds;
out vec4 soil;
void main() {
    vec2 uv = vec2(p.x-uBounds.x,p.z+uBounds.w)/(uBounds.zw-uBounds.xy);
    bool inMap = min(uv.x,uv.y) > .0 && max(uv.x,uv.y) < 1.;
    float mat = .0, edge = -10.;
    if (inMap && (uLayer == 7 || uLayer == 12)) {
        mat = uLayer == 7 ? textureLod(uMaterial,uv,.0).r*255. : kind;
        if (uHasShore) edge = (textureLod(uShore,uv,.0).r*255.-128.)*.05;
    }
    soil = vec4(p.y,round(mat),uHasLight?sky:.9,edge);
}
"""

_VS = """#version 330 core
uniform mat4 uVP;
uniform sampler2D uSoil;
uniform vec3 uMap, uCam;
uniform float uSnow, uClock, uWind;
uniform vec2 uLitter;
in vec4 iCenter, iRadius, iLeaf;
uniform int uSteps;
uniform vec3 uGrid;    // 点の間隔、遠端、細かい芝なら 1
out vec4 root, variation;
float rand2(vec2 a) {
    vec3 h = fract(a.xyx*vec3(.1031,.11369,.13787));
    h += dot(h,h.yzx+19.19);
    return fract((h.x+h.y)*h.z);
}
float patch(vec2 p) {
    vec2 i=floor(p), f=fract(p);
    f=f*f*(3.-2.*f);
    return mix(mix(rand2(i),rand2(i+vec2(1.,0.)),f.x),
               mix(rand2(i+vec2(0.,1.)),rand2(i+1.),f.x),f.y);
}
// 地図の広葉樹の枝から離れた花弁と落ち葉。空気抵抗で横に流れ、最後は地面か水面に留まる。
void fallingLeaf() {
    bool petal = uLitter.y > .0;
    if (petal && iLeaf.r < .739*iLeaf.g) return;
    vec2 id = vec2(iCenter.w*59.,float(gl_VertexID)+.34);
    float seed = rand2(id);
    float amount = petal ? uLitter.y : uLitter.x;
    if (rand2(id+.482)>amount) return;
    float angle = rand2(id+.712)*6.2831;
    float radius = sqrt(rand2(id+.392))*.95;
    vec2 offset = vec2(cos(angle),sin(angle))*iRadius.xz*radius;
    float start = iCenter.y+iRadius.y*(rand2(id+.98)-.44)*sqrt(1.-radius*radius);
    float period = (31.+21.*seed)*(petal ? 1.16 : 1.);
    float age = mod(period*rand2(id+5.3)+(uWind>.0 ? uClock : .0),period);
    float velocity = (petal ? .63 : 1.124)*(.83+.44*rand2(id+.66));
    float t = min(age,10.);
    float stepM = age-(1.-exp(-5.*age))*.2;
    float flutter = t*(2.1+3.1*seed)+angle;
    vec2 drift = vec2(.305,.213)*(.58+.54*seed)*uWind;
    vec2 swing = .37*vec2(cos(flutter),sin(flutter*.731));
    vec2 landing = iCenter.xz+offset;
    vec2 uv = (landing-uMap.xy)*(.5/uMap.z)+.5;
    vec4 soil = textureLod(uSoil,uv,.0);
    float drop = max(.0,start-soil.x);
    float fly = min(stepM,drop/velocity);
    float a = fly*(2.1+3.1*seed)+angle;
    vec2 xz = landing+fly*drift+.33*vec2(cos(a),sin(a*.731));
    uv = (xz-uMap.xy)*(.5/uMap.z)+.5;
    soil = textureLod(uSoil,uv,.0);
    if (soil.y < .5 || start <= soil.x || max(abs(uv.x-.5),abs(uv.y-.5)) > .499) return;
    float height = max(.0,start-soil.x-velocity*stepM);
    float air = smoothstep(.0,.31,height);
    float layer = (soil.y==4. || soil.y==13.) ? .054 : .012;
    if (soil.w > .0) {
        layer=.013;
        xz += swing*.075*(1.-air)*uWind;
    }
    vec3 p=vec3(xz.x,soil.x+height+layer+seed*.005,xz.y);
    vec4 q=uVP*vec4(p,1.);
    if (max(abs(q.x),abs(q.y)) > q.w+.31) return;
    float extent = (petal ? .012+.016*seed : .037+.042*seed)*(.79+.19*min(iRadius.y,2.8));
    extent *= smoothstep(.0,.28,age)*(1.-smoothstep(period-3.,period,age));
    float distanceM=length(p-uCam);
    extent *= smoothstep(.68,2.9,distanceM)*(1.-smoothstep(.56,1.,distanceM/(petal?34.:52.)));
    if (extent<.002) return;
    root=vec4(p,petal ? 5. : 4.);
    variation=vec4(extent,seed,air,soil.z);
}
void main() {
    root = vec4(.0);
    variation = vec4(.0);
    gl_Position = vec4(0.,0.,0.,1.);
    if (uLitter.x+uLitter.y>.0) { fallingLeaf(); return; }
    float stepM = uGrid.x;
    vec2 tile = floor(uCam.xz/stepM) + vec2(gl_VertexID%uSteps,gl_VertexID/uSteps) - float(uSteps/2);
    vec2 key = mod(tile,11093.)+uGrid.z*77.7;
    vec2 xz = stepM*(tile+vec2(rand2(key),rand2(key-2.71)));
    vec2 delta = xz-uCam.xz;
    float radius = uGrid.y;
    if (dot(delta,delta) > radius*radius) return;
    vec2 uv = (xz-uMap.xy)*(.5/uMap.z)+.5;
    if (min(uv.x,uv.y) < .0 || max(uv.x,uv.y) > 1.) return;
    vec4 ground = textureLod(uSoil,uv,0.);
    float m = ground.y;
    bool grass = m == 4. || m == 13. || m == 14.;
    bool shore = ground.w > -2.6 && ground.w < .38 && (grass || m == 9. || m == 12. || m == 15. || m == 17.);
    if (!grass && !shore) return;
    vec3 p = vec3(xz.x, ground.x, xz.y);
    vec4 q = uVP*vec4(p,1.);
    if (max(abs(q.x),abs(q.y)) > q.w+2.7) return;
    float dist = distance(p,uCam);
    float rand = rand2(key+33.777);
    float d = -ground.w;
    float zone = patch(xz*.343)*.72 + patch(xz*1.39)*.28;
    float seed = rand2(key+1.5657);
    float dry = patch(xz*.171+4.27);
    bool close = uGrid.z > .5;
    float type = 1.;
    float h = (.070+.053*seed+.038*dry) * (.68+.6*zone);
    if (m == 13.) h *= 1.57;
    if (shore) {
        // 岸の草むらと水に半分入った丸石の間に、砂利浜を残す。
        float clump = patch(xz*.50+4.21)*.78 + patch(xz*2.3)*.22;
        float cover = smoothstep(-.18,.58,d) * (1.-smoothstep(1.03,2.41,d));
        if (d < 1.38 && (.24+clump*.71+seed*.51) > .68+abs(d-.18)*.58) {
            type = 3.;
            h = (close ? .043 + .076*rand : .077 + .24*rand) * (.56+.94*zone);
        } else if (m != 17. && zone > .33 && cover*(.22+.78*zone) > .15+.49*seed) {
            type = 2.;
            h = mix(.275,.85,zone)*(.55+.47*rand);
            h *= close ? .48+.35*seed : 1.;
            dry = clump;
        } else if (!grass || d < .61) return;
    }
    if (type == 1. && (ground.w > .0 || dist > radius*.72)) return;
    if (type == 1.) radius *= .72;
    h *= 1.-smoothstep(radius*.64,radius,dist);
    if (type < 2.5) h *= 1.-smoothstep(0., type == 1. ? .56 : 1.5,uSnow);
    if (h < .008) return;
    root = vec4(p,type);
    variation = vec4(h,seed,dry,ground.z);
}
"""

_GS = """#version 330 core
layout(points) in;
layout(triangle_strip,max_vertices=56) out;
in vec4 root[], variation[];
uniform mat4 uVP;
uniform float uClock, uWind, uSnow, uDry;
uniform vec3 uGrid;
out vec3 vPos, vNormal, vColor;
out vec2 vSurface;
float random(float p) {
    p = fract(p*.1031);
    p *= p+33.33;
    return fract(p*(p+p));
}
void vertex(vec3 p, vec3 n, vec3 color) {
    vPos=p;
    vNormal=n;
    vColor=color;
    vSurface=vec2(root[0].w,variation[0].w);
    gl_Position=uVP*vec4(p,1.);
    EmitVertex();
}
void stone(vec3 p, float h, float seed, float dry) {
    vec3 tint=mix(vec3(.232,.208,.182),vec3(.50,.49,.446),seed);
    tint=mix(tint,tint*vec3(.73,.79,.63),smoothstep(.64,.98,dry));
    float scatter=6.28*random(seed*77.33);
    vec3 size=vec3(h,h*(.42+.40*random(51.*seed)),h*(.52+.67*random(91.*seed)));
    float cs=cos(scatter), ss=sin(scatter);
    mat2 turn=mat2(cs,ss,-ss,cs);
    for (int r=0;r<3;r++) {
        for (int i=0;i<8;i++) {
            float a = scatter + .8975979*float(i%7);
            float d = .764+.47*random(a*11.17);
            vec3 axis = vec3(sin(a),.0,cos(a));
            for (int j=0;j<2;j++) {
                int ring = r+j;
                float y = ring == 0 ? -.74 : ring == 1 ? .08 : ring == 2 ? .62 : .87;
                float w = ring == 0 ? .88 : ring == 1 ? 1. : ring == 2 ? .79 : .0;
                vec3 local = axis*d*w + vec3(.19*y,y + .17*w*(random(a)-.5),.09*y);
                vec3 n = normalize(axis*w + vec3(.0,y+.076,.0));
                local *= size;
                local.xz = turn*local.xz;
                n.xz = turn*n.xz;
                vertex(p+local,n,tint*(.76+.24*y));
            }
        }
        EndPrimitive();
    }
}
// 葉脈の両側で折れた葉と、縁が反る花弁。回転軸を傾けながら舞う。
void petal(vec3 p,float size,float seed,float air,bool flower) {
    float roll = random(seed*78.+1.);
    float yaw = seed*6.283+uWind*air*sin(.82*uClock+7.13*roll)*1.74;
    float angle = (.025+.094*seed)+air*sin(uClock*(3.4+1.7*roll)+yaw)*1.34*uWind;
    vec3 longAxis = vec3(cos(yaw),.0,sin(yaw));
    vec3 side = vec3(-longAxis.z*cos(angle),sin(angle),longAxis.x*cos(angle));
    vec3 up = cross(side,longAxis);
    vec3 tint = mix(vec3(.74,.114,.032),vec3(.97,.597,.076),roll);
    if (flower) tint = mix(vec3(.96,.574,.649),vec3(1.,.874,.899),roll);
    if (!flower) tint *= .69+.26*seed+.13*air;
    for(int halfLeaf=0;halfLeaf<2;halfLeaf++) {
        float turn = halfLeaf==0 ? -1. : 1.;
        vec3 n = normalize(up-side*.241*turn);
        for(int i=0;i<6;i++) {
            float f = float(i)*.20;
            float width = sqrt(max(.0,1.-4.*(f-.5)*(f-.5)))*(flower ? .47+.52*f : .698-.34*f);
            vec3 vein = p + size*((2.*f-1.)*longAxis+.32*(f-.5)*(f-.5)*up);
            vertex(vein,up,tint*(.91+.19*f));
            vertex(vein+size*width*(turn*side+.26*up),n,tint*(.79+.41*f));
        }
        EndPrimitive();
    }
}
void main() {
    vec4 item=root[0];
    if (item.w < .5) return;
    vec3 p=item.xyz;
    float h=variation[0].x;
    float seed=variation[0].y;
    float dry=variation[0].z;
    if (item.w > 3.5) {
        petal(p,h,seed,dry,item.w>4.5);
        return;
    }
    if (item.w > 2.5) {
        stone(p,h,seed,dry);
        return;
    }
    bool reed=item.w>1.5;
    float radius=reed?.11:uGrid.x*.50;
    float breeze = .51+.40*sin(dot(p.xz,vec2(.62,.41))+uClock*1.94)+.15*sin(dot(p.xz,vec2(2.2,1.8))+uClock*3.72);
    vec3 bend = vec3(.166,.0,.107) * uWind * breeze;
    vec3 green=mix(vec3(.214,.36,.124),vec3(.415,.52,.218),seed);
    if (reed) green=mix(vec3(.174,.324,.138),vec3(.39,.526,.204),seed);
    green=mix(green,vec3(.53,.478,.295),smoothstep(.60,.98,dry)*.73);
    if (reed) green=mix(green,vec3(.52,.42,.257),max(uSnow, uDry));
    else green *= mix(vec3(1.),vec3(1.33,.94,.96),uDry);
    int count=reed?9:8;
    for(int i=0;i<count;i++) {
        float v=float(i);
        float a=v*2.39996 + 6.2831*seed;
        float blade=random(a);
        vec3 side=vec3(sin(a),.0,cos(a));
        vec3 dir = vec3(side.z,.0,-side.x);
        float height=h*(.46+.65*blade);
        vec3 foot=p+dir*radius*random(a+1.)-vec3(.0,reed?.096:.036,.0);
        float width=(reed?.013:.0063)*(.72+.69*blade);
        vec3 lean=dir*(reed?.14+.65*random(a-1.3):.22+.83*random(a-1.3));
        vec3 tip=foot+height*(vec3(.0,1.16,.0)+bend+lean);
        vec3 knee=mix(foot,tip,.49)+height*(vec3(.0,.16,.0)-.14*lean);
        vec3 left=side*width;
        vec3 base=-dir*.42+vec3(.0,.46,.0);
        vec3 top=dir*.38+vec3(.0,.78,.0);
        vec3 c=green*(.79+.42*random(a*6.7));
        vertex(foot-left,base,c*.48);
        vertex(foot+left,base,c*.48);
        vertex(knee-left*.83,base,c*.83);
        vertex(knee+left*.83,top,c*.91);
        vertex(tip,top,c*vec3(1.23,1.16,.88));
        EndPrimitive();
        if (reed && i==0 && seed>.69 && h>.31) {
            // スゲの穂
            vec3 bristle=left*.57;
            vec3 apex=tip+(tip-knee)*.38;
            vertex(tip-bristle,base,vec3(.39,.29,.16));
            vertex(tip+bristle,base,vec3(.51,.39,.23));
            vertex(apex-bristle,top,vec3(.64,.55,.35));
            vertex(apex+bristle,top,vec3(.69,.59,.39));
            EndPrimitive();
        }
    }
}
"""

_FS = """#version 330 core
in vec3 vPos, vNormal, vColor;
in vec2 vSurface;
uniform vec3 uCam,uSunDir,uSunCol,uAmb,uHorizon;
uniform vec4 uClip,uLightB;
uniform float uWet,uSnow,uOvercast,uNight,uGrade;
uniform sampler2D uLightMap;
uniform sampler2DShadow uShadow;
uniform mat4 uLightVP;
uniform bool uShadowOn;
layout(location=0) out vec4 color;
layout(location=1) out vec4 normal;
""" + shadow_detail.NEAR + """
float hash(vec2 p) {
    vec3 q=fract(vec3(p.xyx)*vec3(.1099,.1157,.1319));
    q+=dot(q,q.yxz+31.32);
    return fract((q.x+q.y)*q.z);
}
void main() {
    if (uClip.y>.5 && dot(uClip,vec4(vPos,1.)) < .018) discard;
    vec3 n=normalize(vNormal);
    vec3 eye=normalize(uCam-vPos);
    vec3 albedo=vColor;
    float sh=1.;
    if (uShadowOn) {
        vec3 q=(uLightVP*vec4(vPos+vec3(0.,.11,0.),1.)).xyz*.5+.5;
        sh=texture(uShadow,vec3(q.xy,q.z-.00013));
        sh=visibility(vPos,vec3(0.,1.,0.),sh,false);
        sh=mix(sh,.60,uOvercast);
    }
    float nl=dot(n,uSunDir);
    float back=pow(max(-dot(eye,uSunDir),.0),3.);
    vec3 sun=uSunCol*sh;
    float glint=.0;
    if (vSurface.x>2.5 && vSurface.x<3.5) {
        vec2 uv = vPos.xz+vPos.y*vec2(.37,.51);
        float grain=hash(floor(uv*175.));
        float mineral=hash(floor(uv*53.3));
        float pixelM=max(length(dFdx(vPos)),length(dFdy(vPos)));
        float visible=1.-smoothstep(.004,.019,pixelM);
        albedo*=.923+(.19*(grain-.5)+.10*(mineral-.5))*visible;
        vec3 face = normalize(cross(dFdx(vPos),dFdy(vPos)));
        n=normalize(mix(n,face,.41));
        float ice=smoothstep(.04,.82,n.y+.22*(grain-.5))*uSnow;
        albedo=mix(albedo,vec3(.83,.87,.92),ice);
        glint=pow(max(dot(normalize(uSunDir+eye),n),.0),42.)*.14;
        nl=max(.0,nl);
    } else {
        nl=clamp(nl*.73+.19+back*.33,.0,1.);
        albedo*=1.-.18*uWet;
    }
    vec3 lit=albedo*sqrt(max(vec3(.0),uAmb*uAmb*(.48+.74*vSurface.y)+sun*uSunCol*nl));
    vec3 rgb=(lit+glint*sun)*uGrade;
    if (uNight>.0) {
        vec2 uv=vec2(vPos.x-uLightB.x,vPos.z+uLightB.w)/(uLightB.zw-uLightB.xy);
        vec3 lamp=textureLod(uLightMap,uv,.0).rgb;
        lamp=lamp*lamp*2.;
        vec3 night=vec3(.129,.164,.241)+lamp*1.08/(1.+lamp*.85);
        rgb=mix(rgb,albedo*night,uNight);
    }
    color=vec4(mix(rgb,uHorizon,distance(uCam,vPos)*.00018),0.);
    normal=vec4(.0);
}
"""


class Meadow:
    def __init__(self, renderer):
        ctx = renderer.ctx
        self.mapping = ctx.program(vertex_shader=_MAP_VS,fragment_shader=_MAP_FS)
        self.p = ctx.program(vertex_shader=_VS,geometry_shader=_GS,fragment_shader=_FS)
        self.points = ctx.vertex_array(self.p,[])
        self.leaves = ctx.buffer(reserve=256*64,dynamic=True)
        self.scatter = ctx.vertex_array(self.p,[
            (self.leaves,"4f 4f 4f 16x /i","iCenter","iRadius","iLeaf")])
        self.field = ctx.texture((1280,1280),4,dtype="f2")
        self.field.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth = ctx.depth_renderbuffer(self.field.size)
        self.fbo = ctx.framebuffer([self.field],depth_attachment=self.depth)
        self.layer_vaos = {}
        for i, mesh in enumerate(renderer.meshes):
            if mesh["layer"] in (1,2,3,4,6,7,8,9,12):
                ib,attrs = mesh["patch"]
                self.layer_vaos[i] = ctx.vertex_array(self.mapping,attrs,index_buffer=ib,index_element_size=4)
        self.center, self.layers = None, None
        self.range = 80.
        self.ready = False

    def release(self):
        for item in (*self.layer_vaos.values(),self.fbo,self.field,self.depth,self.points,
                     self.scatter,self.leaves,self.p,self.mapping):
            item.release()

    def update(self,r,cam):
        eye = cam["eye"]
        self.ready = False
        if not r.layer_visible.get("ground",True) or not r.layer_visible.get(7,True):
            return
        if abs(float(eye[1])-r.height_at(eye[0],-eye[2])) > 76.:
            return
        self.ready = True
        xy = eye[[0,2]]
        # 原点を整数 m ごとにそろえる。移動時にも標高を量る点の間隔 (1/8 m) が変わらない。
        layers = tuple(i for i in self.layer_vaos if r.layer_visible.get(r.meshes[i]["layer"],True))
        if self.center is not None and self.layers == layers and np.max(np.abs(self.center-xy)) < 13.5:
            return
        self.center = np.round(xy)
        self.layers = layers
        self.fbo.use()
        self.fbo.clear(0.,0.,0.,-10.,depth=1.)
        r.ctx.enable(moderngl.DEPTH_TEST)
        r.ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        p = self.mapping
        p["uMap"].value = (*self.center,self.range)
        p["uBounds"].value = r.mat_b
        r.textures[r.mat_id].use(4)
        p["uMaterial"].value = 4
        shore = r.textures.get(r.shore_id)
        (shore or r.no_light).use(7)
        p["uShore"].value = 7
        p["uHasShore"].value = shore is not None
        runs = None
        if r.cells is not None:
            coords = r.cells["center"][:,[0,2]]
            vis = np.abs(coords-self.center) <= self.range + r.cells["extent"][:,[0,2]]
            runs = r._runs(r.cells,vis.all(axis=1))
        for i in layers:
            vao = self.layer_vaos[i]
            mesh = r.meshes[i]
            p["uLayer"].value = int(mesh["layer"])
            p["uHasLight"].value = bool(mesh["surf"][1])
            if runs is None or not mesh["celled"]:
                vao.render(moderngl.TRIANGLES)
            else:
                for first,count in runs.get(i,()):
                    vao.render(moderngl.TRIANGLES,first=first,vertices=count)

    def render(self,r,cam,sun,wx,tick,shadows):
        if not self.ready:
            return
        p = self.p
        self.field.use(0)
        p["uSoil"].value = 0
        p["uMap"].value = (*self.center,self.range)
        p["uVP"].write(np.ascontiguousarray(cam["vp"].T,"f4").tobytes())
        p["uLightVP"].write(np.ascontiguousarray(r.light_vp.T,"f4").tobytes())
        p["uShadow"].value = 1
        p["uLightMap"].value = 2
        p["uShadowOn"].value = bool(shadows)
        shadow_detail.bind(r.detail_shadow,p,shadows)
        p["uClip"].value = tuple(wx.get("clip",(.0,)*4))
        p["uCam"].value = tuple(cam["eye"])
        p["uClock"].value = tick
        p["uWind"].value = float(r.sway)*(1.+.72*wx["rain"])
        p["uWet"].value = wx["wet"]
        p["uOvercast"].value = wx["oc"]
        p["uSnow"].value = wx["cover"]
        _, autumn, winter, bloom = seasons.calendar(r)
        p["uDry"].value = max(autumn,winter)
        p["uLitter"].value = (.0,.0)
        p["uNight"].value = float(r.night_t)
        p["uGrade"].value = wx["grade"]
        p["uLightB"].value = r.light_b
        for name,key in (("uAmb","amb"),("uSunDir","dir"),("uSunCol","col"),("uHorizon","horizon")):
            p[name].value = tuple(sun[key])
        high = r.quality > 2
        mirror = "clip" in wx
        coarse = .33 if high else .41
        passes = [(coarse,64. if high else 56.,0.)]
        if not mirror and r.quality >= 2:
            passes.append((.089 if high else .119,24. if high else 19.,1.))
        for spacing,dist,sub in passes:
            steps = 2*(int(math.ceil(dist/spacing))+1)
            p["uSteps"].value = steps
            p["uGrid"].value = (spacing,dist,sub)
            self.points.render(moderngl.POINTS,vertices=steps**2)
        if (wx["cover"]<.20 and max(autumn,bloom)>.21 and r.foliage and r.layer_visible.get(5,True)):
            arr,pos = r.foliage.models[0][:2]
            x,y,z = cam["eye"]
            visible = (pos[0]-x)**2 + (pos[2]-z)**2 < 61.**2
            trees = arr[visible]
            p["uLitter"].value = (autumn**3,bloom**2)
            for start in range(0,len(trees),256):
                batch = trees[start:start+256]
                self.leaves.write(batch)
                self.scatter.render(moderngl.POINTS,vertices=264 if bloom else 132,instances=len(batch))
