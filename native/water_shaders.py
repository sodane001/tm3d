"""水面の波・吸収・反射。流れは地面の材質と同じ範囲の画像から読み取る。"""

import wavefield

SURFACE = wavefield.FIELD + """
uniform vec4 uPlaneClip;
uniform sampler2D uShore;
uniform bool uHasShore;
uniform vec4 uBasins[8];      // 水盤下段の中心点と内側の半径
uniform int uBasinCount;

vec4 nearestBasin(vec3 pos) {
    vec4 b = vec4(.0);
    for (int i=0;i<uBasinCount;i++) {
        vec4 item = uBasins[i];
        if (length(pos.xz-item.xz) < item.w+.66 && abs(pos.y-item.y) < 14.) b = item;
    }
    return b;
}

float coast(vec2 uv, vec2 p) {
    float sd = (textureLod(uShore,uv,.0).r * 255.-128.)*.05;
    if (abs(sd) < .74) {
        sd += .31*(vnoise(p*2.42)-.5) + .064*(vnoise(p*12.7)-.5);
        sd += .028*sin(3.1*uTime + dot(p,vec2(.63,.81))) * (1.-uSnow)*uWaveGain;
    }
    return sd;
}

// 岸の小石。近くでだけ一粒ずつ光の当たる面と濡れた隙間をつくる。
vec3 shoreFinish(vec3 base, float distanceM, float px, inout vec3 bump, vec2 p) {
    float grass = vnoise(p*.54)*.61 + vnoise(p*2.91)*.39;
    float sand = 1.-smoothstep(.25,1.29,distanceM+(grass-.5)*.85);
    vec3 tint = mix(vec3(.25,.20,.158),vec3(.447,.418,.36),vnoise(p*4.2));
    float grain = (.58*vnoise(p*28.)+.42*vnoise(p*64.)-.5)*(1.-smoothstep(.029,.12,px));
    float fine = 1.-smoothstep(.047,.27,px);
    if (fine > .0 && sand > .0) {
        vec2 q = p*vec2(6.5,7.35);
        vec2 cell = floor(q);
        vec2 off = vec2(.5);
        float d2=1., choice=.0;
        for (int y=-1; y<=1; y++) for (int x=-1; x<=1; x++) {
            vec2 point = cell + vec2(x,y);
            vec2 center = point + .15+.70*vec2(hash(point),hash(point+.77));
            vec2 rel = q-center;
            if (dot(rel,rel) < d2) { off=rel; d2=dot(rel,rel); choice=hash(point+43.); }
        }
        float stone = 1.-smoothstep(.058,.177+.091*choice,d2);
        tint *= mix(1.,.69+stone*(.29+.51*choice),fine);
        bump.xy -= off * stone * sand * fine * 2.;
    }
    tint *= (.76+.39*grain+.39*smoothstep(.04,.68,distanceM));
    return mix(base, tint, sand);
}



float fault(vec2 p,float px,float thickness) {
    vec2 cell=floor(p);
    float a=10., b=10.;
    for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++) {
        vec2 k=cell+vec2(i,j);
        vec2 v=k+.085+.83*vec2(hash(k+17.),hash(k+7.16))-p;
        float d=dot(v,v);
        b=min(b,max(d,a));
        a=min(a,d);
    }
    float gap=sqrt(b)-sqrt(a);
    return (1.-smoothstep(.0,thickness+px,gap))*min(1.,1.6*thickness/max(px,.0001));
}

float iceLines(vec2 p, float px) {
    float a = vnoise(p*.71)*.19 + vnoise(p*3.5)*.058;
    vec2 q = mat2(.84,-.54,.54,.84) * p + a;
    float sheet=fault(q*.38,px*.38,.0077);
    float hair=fault(q*.975+vec2(.41,.71),px*.975,.0066);
    float worn=smoothstep(.33,.64,vnoise(q*.83));
    return (sheet+hair*1.17*worn)*(1.-smoothstep(.08,.32,px));
}

vec3 waterColor(vec3 v, vec3 n, float sh, float dist, float px, vec2 dx, vec2 dy, bool basin, float shore,
                out vec3 wn, out float reflection, out float roughness, out float ice) {
    vec2 p = vPos.xz;
    vec2 uv = vec2((p.x-uMatB.x)/(uMatB.z-uMatB.x), (p.y+uMatB.w)/(uMatB.w-uMatB.y));
    vec4 flow = !basin && uHasFlow > .5 ? textureLod(uFlowMap,uv,.0) : vec4(.50,.50,.18,.0);
    float speed = flow.a;
    float running = smoothstep(.055,.34,speed);
    float fromEdge = basin ? .38 : flow.b * 42.5;
    if (!basin && uHasShore) fromEdge = mix(max(shore,.0), fromEdge, smoothstep(4.,6.,shore));
    vec2 tangent = normalize(vec2(flow.r*2.-1.,1.-flow.g*2.) + 1e-4);
    vec2 velocity = tangent*(.19+.89*speed)*running;
    float near = 1.-smoothstep(7.,96.,dist);
    float far = smoothstep(62.,345.,dist);
    float waterDepth = mix(.62,2.45,running)*(1.-exp(-.33*fromEdge));
    if (basin) waterDepth = .26;
    float banks = 1.-smoothstep(.25,3.1,fromEdge);
    float moisture = vnoise(p*.185) * .69 + vnoise(p*.91) * .31;
    float frozen = smoothstep(.03,.84,uSnow)*uSnowOpt2.z;
    ice = frozen * (1.-smoothstep(.12, .44, speed + (moisture - .5)*.44));
    if (basin) ice = frozen;
    // 大きなうねりと短い重力波、細かな風波。風と水流の速さを分けて、各波長の位相を進める。
    vec2 wakeMask = vec2(.0);
    if (running>.0 && dist<220.) wakeMask = wake(p,uTime,velocity);
    vec4 swell = wave(p,dx,dy,29.6,uTime);
    vec4 current = riverPattern(p, dx, dy, velocity, uTime);
    mat2 wind = mat2(.763,.646,-.646,.763);
    vec4 small = wave(wind*p,wind*dx,wind*dy,4.22,uTime);
    vec2 micro = wave(p.yx,dx.yx,dy.yx,1.14,uTime).gr;
    vec2 gain = swellGain(speed);
    vec2 g = swell.rg*gain.x + current.rg*gain.y;
    g += transpose(wind)*small.rg*(.031+.051*running)*uWaveGain;
    g += micro*(.021+.031*running)*uWaveGain;
    g += (small.rg+.87*micro)*(.28*wakeMask.x+.16*wakeMask.y)*uWaveGain;
    float whiteWater = .0;
    float lighting = .0;
    if (basin) {
        g += transpose(wind)*small.rg*.067 + current.rg*.036;
        vec4 b = nearestBasin(vPos);
        if (b.w > .0) {
            vec2 span = p-b.xz;
            float radius = length(span);
            float pool = clamp((b.w+.41)*.3,1.,3.2);
            float gap = radius-pool-.25;
            float splash = exp(-3.8*abs(gap));
            vec2 wave = normalize(span+1e-4) * sin(18.6*gap - uTime*8.) * exp(-.43*abs(gap));
            g += wave*.084 + splash*small.xy*.21;
            whiteWater = splash*(.42+.35*small.b);
            lighting = (.22+.78*exp(-.83*abs(gap))) * (1.-ice);
        }
    }
    g *= (.54 + .25*running + .67*uRain) * (1.-.40*far);
    if (uRain > .0 && near > .0) g += rainWaves(p,uTime,px)*.19*near*uRain*outsideRoof(vPos,n);
    vec2 frost = (vec2(vnoise(p*3.7),vnoise(p*4.5-173.)) - .5) * .019;
    g = mix(g, frost, ice);
    // 池の岸際に元の標高格子の法線を残すと、波がないとき三角形の境目で鏡像が折れる。
    vec2 tilt = n.xz * (1.-smoothstep(.023,.125,length(n.xz))) * running;
    wn = normalize(vec3(g.x+tilt.x, 1., g.y+tilt.y));
    vec3 r = reflect(-v,wn);
    float nv = clamp(dot(v,wn), .0, 1.);
    float fresnel = .0204 + .9796*pow(1.-nv,5.);
    // TM3D の出力は表示色に近いので、線形の反射率をそのまま掛けると正面が黒く沈む。
    reflection = (.087 + .75*sqrt(fresnel)) * (1.-.25*ice);
    // 風がやむと水面の細かな凹凸も減り、映る星や窓の輪郭が戻る。
    float ruffled = basin ? 1. : smoothstep(.01,.27,uWaveGain);
    roughness = .038 + (.023 + .061*running + .075*far)*ruffled + .048*uRain + .175*ice;
    float sunlight = sh*(1.-.90*uOvercast);
    vec3 key = uSunCol * sunlight;
    vec3 irradiance = uAmb * .93 + key * sqrt(max(.0,uSunDir.y)) * .76;
    // 浅い岸で透ける底の砂と石。深くなるほど赤から順に吸収され、散乱の青緑が残る。
    vec3 attenuation = exp(-vec3(1.88,.97,.82) * (waterDepth + .083) * (1.72-.47*nv));
    // 水の屈折率から底の見える位置を求める。斜めにのぞくと岸と川底の間に視差が出る。
    vec3 transmitted = refract(-v,wn,1./1.333);
    vec2 floorXZ = p+transmitted.xz*waterDepth/max(.24,-transmitted.y);
    float granule = .32*vnoise(floorXZ*2.7) + .48*vnoise(floorXZ*12.) + .20*moisture;
    vec3 floorColor = mix(vec3(.176,.218,.175), vec3(.399,.376,.273),granule);
    if (basin) {
        vec2 join = abs(fract(floorXZ*3.24)-.5);
        float grout = smoothstep(.46-px,.496+px,max(join.x,join.y))*(1.-smoothstep(.023,.17,px));
        floorColor = mix(vec3(.148,.466,.586)*(.82+.30*granule),vec3(.12,.246,.284),.79*grout);
    } else if (near>.0 && banks>.0) {
        vec3 stones=vec3(.0);
        vec3 bed=shoreFinish(floorColor,.44,px,stones,floorXZ);
        vec3 ns=normalize(vec3(-stones.x,1.,-stones.y));
        bed*=.68+.50*max(.0,dot(ns,uSunDir));
        floorColor=mix(floorColor,bed*vec3(.93,1.24,1.18),near*banks);
    }
    // 波の曲率で生まれる集光線。水面を通過した日光が届く位置と深さに合わせる。
    vec3 towardSun=-refract(-uSunDir,vec3(.0,1.,.0),1./1.333);
    vec2 causticXZ=floorXZ+towardSun.xz*waterDepth/max(.4,towardSun.y);
    float band=wave(wind*causticXZ,wind*dx,wind*dy,4.22,uTime).a;
    float ring=wave(causticXZ.yx,dx.yx,dy.yx,1.14,uTime).a;
    float lens=(.46*band+.68*ring+.12*current.a)*uWaveGain;
    float caustics=1.-smoothstep(.014,.102+px,abs(lens-.244));
    caustics*=1.-smoothstep(.012,.083,px);
    floorColor *= (.92+.71*caustics*sunlight*near*(1.-.97*uNight))*(1. - .12*ice);
    vec3 deep = mix(vec3(.035,.181,.182), vec3(.036,.217,.255),running);
    vec3 body = mix(deep, floorColor, attenuation)*irradiance;
    body += vec3(.015,.038,.046) * (.12+sh)*(1.-uNight);
    if (ice > .0) {
        float crack = iceLines(p,px);
        float bubbles = smoothstep(.826,.963,vnoise(p*48.))*(1.-smoothstep(.008,.065,px));
        float grain = vnoise(p*9.8)*.55+vnoise(p*27.)*.45;
        float crystal = mix(.32,.69,moisture) + .119*granule+.126*grain;
        vec3 plate = irradiance * (vec3(.394,.691,.789)*crystal+vec3(.594,.722,.751)*(.69*crack+.39*bubbles));
        body = mix(body,plate,ice);
        roughness = mix(roughness,.126+.162*moisture,ice);
    }
    // 薄く途切れる泡と流れに沿う筋。動かす模様には局所的な向きの急変を入れない。
    float foam = .0;
    if (running > .0) {
        vec2 trail = vec2(dot(p,vec2(.874,.486)), dot(p,vec2(.486,-.874))-1.02*uTime);
        float curl = vnoise(trail*.78+1.36*small.rb);
        vec2 bend = trail*vec2(1.81,.27) + 1.36*current.rg + .77*curl;
        float thread = vnoise(bend)*.62 + .38*vnoise(bend*2.23+vec2(2.,-.12*uTime));
        float streak = smoothstep(.58,.80,thread)*speed*(.54+.46*curl);
        foam = .146*streak + banks*.52*smoothstep(.47,.81,vnoise(p*1.8-vec2(.31,-.73)*uTime));
        float bubbles=.57+.41*small.a+.25*micro.x+.31*current.g;
        foam += (.87*wakeMask.x+.65*wakeMask.y)*smoothstep(.087,.88,bubbles);
        // 静かな区間は澄んだまま。橋脚や岸でちぎれた泡だけ、近づくと小さな輪に分かれる。
        if (foam>.016 && px<.035) {
            vec2 distortion=vec2(vnoise(trail*4.),vnoise(trail*3.22-17.));
            vec2 drift=(trail+.18*distortion+.042*current.rg)*28.;
            vec2 cell=floor(drift);
            vec2 u=fract(drift)-.174-.65*vec2(hash(cell),hash(cell-.037));
            float rad=length(u*vec2(.84+.5*distortion.x,.84+.5*distortion.y));
            float radius=.048+.123*hash(cell+2.);
            float pixel=px*27.;
            float film=1.-smoothstep(.013,.05+pixel,abs(rad-radius));
            float bubble=(.42*(1.-smoothstep(radius,radius+.14+pixel,rad))+.79*film)
                         *smoothstep(.56,.8,hash(cell+6.13));
            float fine=(1.-smoothstep(.006,.035,px))*smoothstep(.016,.16,foam);
            float cluster=.42+.49*vnoise(drift*.19)+.48*vnoise(drift*.509);
            foam*=mix(1.,cluster+.51*bubble,fine);
        }
        foam = min(foam,1.)*running * (1.-ice) * (1.-far);
    }
    if (!basin) {
        body *= 1.-.36*exp(-fromEdge*1.09);
        reflection *= .34 + .66*smoothstep(.0,.48,fromEdge);
    }
    body = mix(body, vec3(.854,.943,.934)*irradiance, foam);
    reflection *= (1.-.91*foam);
    // 向かい光が長く伸びる光路。画素より小さい波の反射をなめらかにつなぐ。
    float cone = max(.0,dot(r,uSunDir));
    float sparkle = pow(cone,mix(2400.,746.,roughness)) * (1.30 + .76*near);
    float broad = pow(cone,132.) * (.074 + .13*running);
    vec3 glow = key*(sparkle+broad) * (.23+.77*sqrt(fresnel)) * (1.-.7*ice);
    if (basin) {
        body += vec3(.116,.416,.621) * uNight * (lighting + .16);
        body = mix(body, mix(vec3(.813,.905,.944),vec3(.483,.912,1.3),uNight), whiteWater*(1.-ice));
    }
    return body * (1.-.83*reflection) + glow;
}
"""


RETURN_LIGHT = """
uniform vec4 uWaterLevel;
uniform mat4 uLightVP;

// 水面を間にして投光器の鏡像と壁を結ぶと、水面での反射点が得られる。
// いちばん効く灯具を選び、その位置の波の曲率で揺らぐ明暗を橋に返す。
vec3 pierLight(vec3 p, vec3 n, float h, inout vec2 where) {
    if (uLampMap.z<=.0 || uLampLayers.y==0) return vec3(.0);
    ivec2 cell=ivec2(floor((p.xz-uLampMap.xy)/uLampMap.z));
    if (any(lessThan(cell,ivec2(0))) || any(greaterThanEqual(cell,textureSize(uLampCells,0)))) return vec3(.0);
    vec4 info=texelFetch(uLampCells,cell,0);
    vec3 best=vec3(.0);
    float brightest=.0;
    ivec4 ids=ivec4(0);
    for (int j=0;j<int(info.y);++j) {
        if ((j & 3)==0) ids=ivec4(lampData(int(info.x)+j/4));
        int id=ids[j & 3]*3;
        vec4 source=lampData(id+1);
        if (source.w!=7. && source.w!=8.) continue;
        vec4 lamp=lampData(id);
        float level=dot(uWaterLevel,vec4(lamp.xyz,1.));
        if (level<.01) continue;
        vec3 d=lamp.xyz-p-2.*level*uWaterLevel.xyz;
        float d2=dot(d,d);
        float fit=max(.0,1.-d2/(lamp.w*lamp.w));
        float amount=(.15+.85*max(.0,dot(n,normalize(d))))*fit*fit/(d2+1.22);
        vec3 power=source.rgb*amount;
        float luma=dot(power,vec3(.29,.55,.16));
        if (luma>brightest) {
            best=power;
            where=p.xz+d.xz*h/(level+h);
            brightest=luma;
        }
    }
    return sqrt(best)*.53;
}

vec3 lightFromWater(vec3 color,vec3 alb,vec3 n,float distanceM,float px) {
    bool bowl=uProp==1;
    float level=dot(uWaterLevel,vec4(vPos,1.));
    if (level<-.14 || level>8. || px>.25) return color;
    float h=max(.06,level);
    float visible=(1.-smoothstep(51.,99.,distanceM))*(1.-smoothstep(.064,.25,px));
    vec3 lamp=vec3(.0);
    vec2 sampleAt=vPos.xz;
    if (bowl) {
        vec4 b=nearestBasin(vPos);
        if (b.w<=.0 || length(vPos.xz-b.xz)>b.w+.13 || uSnow*uSnowOpt2.z>.41) return color;
        sampleAt=mix(vPos.xz,b.xz,.066+.147*h);
        lamp=vec3(.084,.287,.565);
    } else {
        if (uFootingCount==0 || !uHasShore) return color;
        if (uNight>.01) lamp=pierLight(vPos,n,h,sampleAt);
    }
    vec3 glow=lamp*uNight;
    float sunlight=(1.-uOvercast)*(1.-uNight)*smoothstep(.044,.28,uSunDir.y);
    if (sunlight>.001) {
        // 反射点にも橋や周辺の建物の影を落とす。
        vec3 ray=reflect(uSunDir,uWaterLevel.xyz);
        vec3 point=vPos+ray*h/max(.079,dot(uSunDir,uWaterLevel.xyz));
        float facing=max(.0,dot(n,ray));
        float direct=1.;
        if (uShadowOn) {
            vec4 q=uLightVP*vec4(point+uWaterLevel.xyz*.052,1.);
            vec3 pos=q.xyz/q.w*.5+.5;
            if (all(lessThan(abs(pos-.5),vec3(.50))))
                direct=textureLod(uShadow,vec3(pos.xy,pos.z-uShadowBias),.0);
            direct=visibility(point,uWaterLevel.xyz,direct,false);
        }
        glow+=vec3(.77,.946,1.)*uSunCol*sunlight*(.045+.295*facing)*direct;
        sampleAt=mix(point.xz,sampleAt,uNight);
    }
    if (!bowl) {
        vec2 shore=(vec2(sampleAt.x,-sampleAt.y)-uMatB.xy)/(uMatB.zw-uMatB.xy);
        float depth=(textureLod(uShore,vec2(shore.x,1.-shore.y),.0).r*255.-128.)*.05;
        visible*=smoothstep(-.1,1.25,depth);
        if (visible<=.0) return color;
    }
    mat2 wind=mat2(.763,.646,-.646,.763);
    vec2 dx=vec2(max(px,.009),.0),dy=dx.yx;
    vec4 a=wave(sampleAt,dx,dy,14.,uTime);
    vec4 b=wave(wind*sampleAt+a.rg*.13,wind*dx,wind*dy,4.22,uTime);
    float field=(.52*a.a+.71*b.a)*max(uWaveGain,bowl?.43:.0);
    float light=1.-smoothstep(.038,.124+px,abs(field-.293));
    float caustic=.19+.33*clamp(.63+field,.0,1.)+1.19*light;
    float rim=(1.-smoothstep(.086,.64,level+.23*b.b))*(bowl?.0:1.);
    vec3 base=color*(1.-.26*visible*rim);
    return base+glow*caustic*(.21+.85*alb)*visible*exp(-h*.134);
}
"""


MIRROR = """
uniform vec4 uMirrorPlane;
uniform sampler2D uMirror, uMirrorDepth;
uniform mat4 uMirrorVP;

// 反転視点での奥行きから、岸の近い物体と遠くのものの波によるずれ幅を変える。
vec4 waterReflection(vec3 p, vec3 ray, float rough, float dist) {
    float dy = abs(dot(uMirrorPlane,vec4(p,1.)));
    float weight = 1.-smoothstep(.13 + .006*dist, .61 + .022*dist, dy);
    if (uMirrorPlane.y < .5 || weight < .001) return vec4(.0);
    vec4 b = uMirrorVP*vec4(p,1.);
    vec4 d = uMirrorVP*vec4(ray,.0);
    if (b.w <= .0 || d.w <= .015) return vec4(.0);
    vec2 center = b.xy/b.w*.5+.5;
    vec2 delta = d.xy/d.w*.5+.5-center;
    float z = lin(textureLod(uMirrorDepth,center,.0).r);
    vec2 pixel = center + delta * clamp(1.-b.w/z, .025, 1.);
    float z2 = lin(textureLod(uMirrorDepth,pixel,.0).r);
    if (z2 < b.w*.981) pixel = center + delta*.075;
    vec2 edge = min(pixel,1.-pixel);
    weight *= smoothstep(.006,.063,min(edge.x,edge.y));
    vec2 grad = fwidth(delta) * vec2(textureSize(uMirror,0));
    float filterWidth = clamp(log2(max(1.,length(grad)*.20)), .0, 3.1);
    float ruffled = smoothstep(.038,.061,rough);
    float lod = max(.25, rough * 8.8 - .39 + smoothstep(15.,140.,dist) * .95);
    lod = max(lod*ruffled,filterWidth);
    vec3 c = textureLod(uMirror,pixel,lod).rgb;
    if (uNight > .01 && rough < .29 && ruffled > .005) {
        // さざ波より小さい凹凸に、灯が縦に散る。水面へ映る位置から投影方向に採る。
        float width = (.0028 + .039*rough) * mix(.35,1.,ruffled);
        vec2 axis = vec2(.0, width * clamp(1.-b.w/z,.26,1.));
        float radius = max(lod, min(3.7,log2(max(1.,width*float(textureSize(uMirror,0).y)*.64))));
        vec3 blur = textureLod(uMirror,pixel,radius).rgb*.24;
        for (int i=1; i<=3; ++i) {
            vec2 dv = axis*float(i);
            float gain = i==1 ? .2 : i==2 ? .13 : .05;
            blur += (textureLod(uMirror,pixel+dv,radius).rgb + textureLod(uMirror,pixel-dv,radius).rgb)*gain;
        }
        c = mix(c,blur,.22*uNight*ruffled) + max(blur-.28,.0)*.39*uNight*ruffled;
        c = c / (1.+max(c-1.,.0)*.165);
    }
    return vec4(c,weight);
}
"""
