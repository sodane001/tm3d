"""札幌の天空、雲、天体。画面外のガラス・水面も同じ天空の放射輝度を参照する。"""

import horizon

# 低い雲は厚みのある層を積分する。空は水平線近くの画素が多くなる緯度経度図。
# 日月の円盤と恒星は最終的に見える解像度で描くため、この段階では雲の透過率を残す。
CLOUD_FS = """#version 330 core
uniform sampler3D uVapour, uBillows;
uniform sampler2D uDensity;
uniform mat3 uGalactic;
uniform float uStarGain;
uniform vec3 uEye, uSun, uMoon, uZenith, uHorizon;
uniform float uTime, uOvercast, uMoonLight, uNight, uCloudiness, uSunLight;
uniform int uSteps, uOptics;
uniform vec2 uRes;
uniform vec4 uArea;
layout(location=0) out vec4 o;
const float PI = 3.14159265;

vec2 field(vec3 p) {
    return textureLod(uVapour, p, 0.).rg;
}
""" + horizon.SHADING + """

// 虹は反太陽点の周り。主虹の内側は明るく、副虹は赤と紫の並びを逆にする。
// 氷晶の暈は逆に光源を中心にし、雲の後ろに置く。角度は度。
vec3 spectralArc(float angle,vec3 peaks,vec3 width) {
    vec3 q=(angle-peaks)/width;
    return exp(-q*q);
}
vec3 waterBow(vec3 color,vec3 d,float cs,float mist) {
    float light=smoothstep(.014,.137,uSun.y)*(1.-smoothstep(.61,.787,uSun.y))*(1.-uOvercast);
    float angle=degrees(acos(-cs));
    if (light<=.0 || angle>59.) return color;
    float amount=light*smoothstep(.0,.141,d.y)*mix(.58,1.,mist);
    vec3 band=spectralArc(angle,vec3(42.17,41.42,40.64),vec3(.56,.62,.68));
    band+=.16*spectralArc(angle,vec3(40.03,39.63,39.23),vec3(.29,.31,.37));
    band+=.38*spectralArc(angle,vec3(50.79,51.96,53.28),vec3(.95,1.06,1.26));
    float shadow=smoothstep(42.,43.61,angle)*(1.-smoothstep(49.48,51.02,angle));
    float inside=1.-smoothstep(39.74,42.98,angle);
    vec3 air=vec3(.713,.756,.783);
    color=mix(color,air,amount*(.099+.146*inside+.174*shadow));
    color*=1.+amount*(.074*inside-.136*shadow);
    return color+band*vec3(.403,.317,.247)*amount;
}
vec3 iceRing(vec3 color,vec3 d,float cs,float cm,float mist,float transmission) {
    bool moon=uSun.y<-.077;
    vec3 source=moon ? uMoon : uSun;
    float angle=degrees(acos(moon ? cm : cs));
    if (angle>45.) return color;
    float high=smoothstep(-.015,.107,source.y)*smoothstep(.0,.107,d.y);
    float amount=high*mix(.44,1.29,mist)*transmission*(1.-uOvercast);
    amount*=moon ? .242*sqrt(uMoonLight) : .87;
    vec3 band=spectralArc(angle,vec3(21.91,22.32,22.74),vec3(.59,.63,.68));
    float diffuse=exp(-abs(angle-23.)*.257)*smoothstep(21.3,23.,angle);
    vec3 tint=moon ? vec3(.76,.889,1.09) : vec3(1.,.923,.822);
    float separation=abs(d.y-source.y);
    float dogAngle=22.+9.*source.y*source.y;
    if (!moon && separation<.116 && source.y<.76) {
        float arc=exp(-separation*separation*1190.)*(1.-smoothstep(.47,.76,source.y));
        vec3 flash=spectralArc(angle-dogAngle,vec3(-.12,.55,1.41),vec3(.96,1.1,1.24));
        float tail=exp(-abs(angle-dogAngle)*.24)*smoothstep(dogAngle-1.,dogAngle+2.,angle);
        color+=tint*(.68*flash+.213*tail)*amount*arc;
    }
    return color+tint*amount*(band*.24+diffuse*.21);
}

vec3 galaxy(vec3 d) {
    // NASA SVS, Deep Star Maps 2020。銀経は中心 0° から左回り。星座線と同じ歳差補正。
    vec3 g = normalize(uGalactic*d);
    vec2 uv = .5-vec2(atan(g.y,g.x+1e-9)*.159154943,asin(clamp(g.z,-1.,1.))*.318309886);
    float span = max(4096.*uArea.z/uRes.x,2048.*uArea.w/uRes.y);
    float mip = max(.0,log2(span)-.19);
    vec2 bands = textureLod(uDensity,uv,mip).rg;
    vec2 mid = textureLod(uDensity,uv,max(2.72,mip)).rg;
    vec2 veil = textureLod(uDensity,uv,5.23).rg;
    // 星粒、暗黒帯、広いにじみを角度ごとに分けて足す。
    float flux = dot(vec3(bands.x,mid.x,veil.x),vec3(.47,.36,.17));
    float light = max(.0,flux-.085);
    float signal = light*3.14/(1.+.77*light);
    float warm = mix(mid.y,veil.y,.38);
    vec3 tint = mix(vec3(.49,.665,1.05),vec3(1.03,.786,.592),smoothstep(.508,.729,warm));
    float center = smoothstep(.47,.98,g.x);
    tint = mix(tint,vec3(1.01,.806,.692),center*.22);
    return tint*signal;
}

float vapor(vec3 p, float storm, float level) {
    float h = (p.y - 1.26) / .78;
    if (h < 0. || h > 1.) return 0.;
    p.xz += vec2(.092, -.038) * h * h;
    vec2 low = textureLod(uVapour,p * vec3(.174, .158, .174) + vec3(.145,.844,.531),level*.80).rg;
    float coverage = .31 * field(p * vec3(.057,.093,.057) + .59).r + .69 * low.r;
    float profile = .155 * pow(h, 2.41) + .192 * max(.0, 1. - h * 9.6);
    float threshold = mix(.675 - .328*uCloudiness + .034*uNight,.25,storm);
    float air = coverage - profile + .066 * (low.g - .5) - threshold;
    if (air < -.16) return .0;
    vec2 cell = textureLod(uVapour,p * vec3(.94,.87,.94) + low.g * .046,level*1.21+.62).rg;
    // 雲塔の成長した丸い面と、そこから風に引きちぎられた細い輪郭。
    vec3 warp = vec3(low.g,cell.g,cell.r)-.5;
    vec2 ball = textureLod(uBillows,p*.69+warp*.122,level*.95).rg;
    vec2 fine = textureLod(uBillows,p*1.79+warp*.263,level*1.34).rg;
    float ridge = .133*(ball.r-.49) + .084*(ball.g-.49);
    float edge = .047*(fine.r-.49) - .029*(fine.g-.49) + .082*(cell.r-.5) + .052*(cell.g-.5);
    float density = max(0.,air + ridge + edge);
    return min(1.,density*9.1) * smoothstep(.0,.185,max(storm,uCloudiness));
}

float lightTo(vec3 p, vec3 light, float storm) {
    // 雲の内部から光源へもたどり、雲の縁と日陰を分ける。
    float depth = vapor(p + light*.052, storm, .48) * .092;
    depth += vapor(p + light*.208, storm, 1.31) * .207;
    depth += vapor(p + light*.536, storm, 1.95) * .421;
    if (uSteps >= 24) depth += vapor(p + light*1.12, storm, 2.5) * .39;
    return exp(-depth*11.6) * .77 + .23 * exp(-depth*2.37);
}

void main() {
    vec2 q = uArea.xy + gl_FragCoord.xy / uRes * uArea.zw;
    float az = (q.x - .5) * (2.*PI);
    float v = (q.y-.25) / .75;
    float el = v<.0 ? tan(atan(10.99557429)*max(-1.,v*3.))/7. : pow(v,1.21)*(.5*PI);
    vec3 d = vec3(cos(el)*sin(az), sin(el), cos(el)*cos(az));
    float y = max(.0, d.y);
    float cs = clamp(dot(d, uSun), -1., 1.);
    float cm = clamp(dot(d, uMoon), -1., 1.);
    float s = max(cs, .0), m = max(cm, .0);
    float clear = 1. - uOvercast;
    float sunset = (1. - smoothstep(.015,.37,uSun.y)) * smoothstep(-.188,-.034,uSun.y);
    float sunUp = smoothstep(-.09,.042, uSun.y);
    float day = smoothstep(-.185, .116, uSun.y);
    float horizon = exp(-3.7 * pow(y, .82));
    // 反太陽方向では丸め誤差で負になり、分数乗が NaN の黒い点列を作るのを防ぐ。
    float along = clamp(.5 + .5 * dot(normalize(d.xz + 1e-6), normalize(uSun.xz + 1e-6)),.0,1.);
    float haze = exp(-max(y, .0) * 11.);
    vec3 warm = mix(vec3(1.,.456,.185), vec3(1.,.956,.829), smoothstep(.0, .34, uSun.y));
    vec3 base = mix(uZenith, uHorizon, horizon);
    // 天頂から地平への青の変化。朝夕の太陽側と反対側で違う色の薄明をつくる。
    base += vec3(.012,.057,.081) * day * clear * (1.-y) * (1.-horizon);
    vec3 belt = mix(vec3(.682,.323,.484), vec3(1.17,.512,.165), pow(along, 3.1));
    float blueHour = smoothstep(-.192,-.075,uSun.y) * (1. - smoothstep(-.045, .064, uSun.y));
    base = mix(base, belt, sunset * clear * exp(-y*5.8) * (.35+.55*along));
    base += vec3(.308,.077,.075)*exp(-abs(d.y-.13)*11.)*sunset*(1.-along)*clear;
    base += vec3(.171,.044,.156) * blueHour * exp(-y*3.8)*clear;
    base += vec3(.022,.092,.191) * blueHour * smoothstep(.08,.35,y)*(1.-y*.68)*clear;
    // 日没直後、太陽の反対側で地球の影が昇る。影の上端の薄明弧は空の奥へ薄くする。
    float lowSun = smoothstep(-.188,-.108,uSun.y) * (1.-smoothstep(-.018,.041,uSun.y));
    float anti = lowSun * clear * (1.-smoothstep(.004,.64,along));
    float penumbra = .027+max(.0,-uSun.y)*1.16;
    float shade = 1.-smoothstep(penumbra-.071,penumbra+.021,y);
    float fringeAltitude = y-penumbra-.028;
    float pink = exp(-fringeAltitude*fringeAltitude*116.);
    vec3 blue = mix(vec3(.169,.267,.465),vec3(.383,.453,.64),day);
    vec3 arch = mix(blue,vec3(.801,.574,.636),.62*pink);
    base = mix(base,arch,anti*(.68*shade+.26*exp(-y*4.2)));
    base += vec3(.072,.042,.032)*anti*pink;
    base += warm * clear * (sunUp*.24*pow(s, 7.) + sunset*.29*pow(s, 22.));
    base += (vec3(.146,.079,.058) * haze + vec3(.053,.028,.063)*exp(-y * 4.1)) * uNight;
    base += vec3(.057,.093,.158) * pow(m, 12.) * uMoonLight * clear;

    // 千切れた高層雲と薄い雲の帯。その下を積雲が違う速さで流れる。
    vec3 eye = uEye * .001;
    eye.y = clamp(eye.y, .0, .58);
    vec3 cir = eye + d * (6.7 / sqrt(y*y+.0025));
    cir.xz -= vec2(.0105,.0012) * uTime;
    vec2 drift = field(vec3(cir.xz*.045,.38));
    cir.xz += drift*.82;
    cir.z += cir.x*.27;
    vec2 hi = field(cir*vec3(.043,.078,.108));
    vec2 glint = field(cir*vec3(.098,.083,.518)+.12*hi.x);
    vec2 tail = field(cir*vec3(.24,.081,.94)+.07*glint.x);
    float veil = smoothstep(.395,.742,.47*hi.r+.184*hi.g+.213*glint.r+.133*tail.g);
    veil *= (.23+.77*smoothstep(.35,.67,drift.g)) * clear * (.42 - .31*uNight);
    veil *= smoothstep(.049,.36,y)*smoothstep(.03,.375,uCloudiness);
    vec3 silk = mix(mix(vec3(.374,.460,.601), vec3(1.,1.,1.03), day),
                    vec3(1.15,.568,.36), sunset*(.39+.56*along));
    base = mix(base,mix(silk,vec3(.19,.24,.31), uNight),veil);

    // キロメートル単位で風に流す。地平線近くでは地球の曲率を近似し、無限遠のちらつきを抑える。
    vec3 wind = vec3(.0049,.0,-.0018) * uTime;
    float curvature = sqrt(y*y + .00102);
    // 水平線に向かうほど雲の中を長く進むので標本を増やす。遠くの細かな雲は予め平均化する。
    float mult = min(3.12, 1.+.286*max(.0,1./curvature-2.));
    int count = int(ceil(float(uSteps)*mult));
    float dt = .78 / (curvature * float(count));
    float level = clamp(log2(dt*22.4),0.,2.80);
    vec3 ray = vec3(d.x, curvature, d.z);
    float first = (1.26-eye.y) / curvature;
    // 太陽の光が消え、月光で雲が浮かぶ間、陰の向きが急に反転しないようにする。
    float keyMix = smoothstep(-.116,-.04,uSun.y);
    vec3 solar = vec3(uSun.x,max(.047,uSun.y),uSun.z);
    vec3 lunar = vec3(uMoon.x,max(.047,uMoon.y),uMoon.z);
    vec3 key = keyMix > .5 ? solar : lunar;
    float trans = 1., illumination = 0., height = 0.;
    float jitter = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711056,.00583715))));
    jitter = mix(.50, jitter, .68 - .46*smoothstep(.07,.39,y));
    for (int i=0; i<128; i++) {
        if (i >= count || trans < .008 || y <= .008 || max(uCloudiness,uOvercast) <= .0) break;
        vec3 p = eye + ray * (first + (float(i)+jitter)*dt) - wind;
        float a = vapor(p, uOvercast, level);
        if (a <= .0) continue;
        float lit = lightTo(p, key, uOvercast);
        if (keyMix > .0 && keyMix < 1.) {
            float other = lightTo(p,keyMix > .5 ? lunar : solar,uOvercast);
            lit = mix(other,lit,max(keyMix,1.-keyMix));
        }
        float opacity = 1. - exp(-a*dt*9.62);
        illumination += trans * opacity * lit;
        height += trans * opacity * clamp((p.y-1.26)/.78,0.,1.);
        trans *= (1.-opacity);
    }
    float coverage = 1.-trans;
    float brightness = illumination / max(.001,coverage);
    float top = height / max(.001,coverage);
    float rim = (1. - brightness) * trans * coverage * 4.;
    vec3 shadow = mix(vec3(.261,.346,.51),vec3(.486,.568,.694),day);
    shadow = mix(shadow,vec3(.453,.344,.418), sunset * (.4+.37*along));
    vec3 lit = mix(vec3(.846,.897,.997),vec3(1.141,1.155,1.168),day);
    lit = mix(lit,vec3(1.40,.626,.301),sunset);
    vec3 cloud = mix(shadow,lit,.83*brightness+.12*top+.054);
    cloud += warm*(.33*brightness*pow(s,6.) + .39*rim*pow(s,15.))*sunUp;
    cloud += warm*(.16+.58*trans)*pow(s,57.)*pow(brightness,.75)*sunUp;
    cloud = mix(cloud,uZenith*(.85+.33*brightness+.15*top), uOvercast*.90);
    vec3 nightCloud = vec3(.147,.131,.174) + vec3(.061,.034,.018)*(1.-top);
    nightCloud += uMoonLight * vec3(.146,.205,.287) * (.36+.64*pow(m,5.)) * brightness;
    nightCloud *= 1.-.45*uOvercast;
    cloud = mix(cloud, nightCloud, 1.-smoothstep(-.169,.018,uSun.y));
    if (uOvercast>.01) {
        // 全天が厚い雲で覆われても、雲底の起伏や遠くの雨脚、街明かりの反射は残す。
        vec3 foot = eye + ray*(.84*first)-wind*1.62;
        vec2 mass = field(foot*vec3(.105,.061,.13));
        vec2 scud = field(foot*.37+mass.x*.22);
        float billow = .61*mass.x+.27*scud.y+.12*field(foot*.98+scud.y*.23).r;
        float fringe = smoothstep(.24,.86,billow);
        float front = pow(s,3.)*(.035+.13*day);
        vec3 gray = mix(uZenith,uHorizon,clamp(.19+.66*exp(-3.5*y),.0,1.));
        gray *= .78+front+.38*(1.-fringe)+.13*brightness;
        gray += vec3(.011,.014,.017)*smoothstep(.54,.9,scud.x)*day;
        vec3 storm = mix(gray,cloud,.27+.11*day);
        storm += uNight*vec3(.037,.021,.011)*exp(-y*3.)*(.27+.88*scud.r);
        cloud = mix(cloud,storm,smoothstep(.12,.97,uOvercast));
    }
    float farFade = mix(smoothstep(.012,.156,y), smoothstep(.006,.076,y), uOvercast);
    cloud = mix(base,cloud,farFade);
    vec3 color = mix(base,cloud,coverage);
    // 低空の霞は日射を少し通す。雲に隠れたときは直射とレンズの光も一緒に弱まる。
    float tr = mix(.59, trans, smoothstep(.0,.107,y)) * (1.-veil*.73) * pow(clear,1.65);
    if (uNight > .1 && uStarGain > .0 && tr > .01) {
        float contrast = .061*uStarGain*uStarGain;
        float night = smoothstep(.057,.197,-uSun.y) * smoothstep(.048,.52,y);
        color += galaxy(d) * contrast * night * tr * (1. - .49*uMoonLight);
    }
    if (uOptics==1) color=waterBow(color,d,cs,smoothstep(.15,.83,glint.g));
    if (uOptics==2) color=iceRing(color,d,cs,cm,smoothstep(.11,.79,hi.g),trans);
    hills(q, d, color, tr);
    // 光球が隠れる日食中は、月の背後から来る直射と空全体の散乱光が弱まる。
    color *= mix(vec3(.061,.089,.141),vec3(1.),pow(uSunLight,.82));
    o = vec4(max(color, .0), tr);
}
"""


LOOKUP = horizon.PROJECTION + """
uniform sampler2D uSkyA, uSkyB;
uniform float uSkyBlend;
vec2 domeUv(vec3 d) {
    return vec2(atan(d.x, d.z + 1e-9) * .159154943 + .5, domeY(d.y));
}
vec4 dome(vec3 d) {
    vec2 uv = domeUv(d);
    return mix(textureLod(uSkyA,uv,.0), textureLod(uSkyB,uv,.0), uSkyBlend);
}
"""


SKY = LOOKUP + """
uniform vec3 uToSun, uToMoon;
uniform float uMoonSize, uMoonLight, uPixelAngle;
uniform mat3 uLunarFrame;
uniform sampler2D uLunar, uLola;
uniform vec4 uUmbra;
uniform float uEarthRadius;

vec2 lunarUv(vec3 s) {
    return .5 + vec2(atan(s.y,s.x+1e-10)*.159154943, -asin(clamp(s.z,-1.,1.))*.318309886);
}
vec3 lunarSurface(vec3 n, float z, out float light) {
    // 正距円筒図法の LROC 全球モザイク。視線に対し斜めになる縁では
    // 地形模様を低い解像度で読み、鏡面のように微分が取れない場所でもちらつかせない。
    vec3 s = normalize(uLunarFrame * n);
    vec2 uv = lunarUv(s);
    float footprint = float(textureSize(uLunar,0).x)*.159154943*uPixelAngle/uMoonSize;
    float mip = log2(max(1., footprint * .75 / max(.33, sqrt(z))));
    vec3 surface = textureLod(uLunar,uv,mip).rgb;
    vec3 sun = uLunarFrame*uToSun;
    float mu = dot(s,sun);
    float cosine = mu;
    float shadow = 1.;
    // 望遠テクスチャに切り替えても、起伏の表示限界は画面内の月の直径で決める。
    float lod = mip - log2(float(textureSize(uLunar,0).x) / 1024.);
    if (lod < 3.45 && mu > -.22) {
        // レーザー高度計の標高から法線を求める。月の明暗境界では
        // 太陽の方向に沿って山やクレーターの縁による遮蔽も計算する。
        vec3 east = normalize(vec3(-s.y,s.x+1e-8,.0));
        vec3 north = cross(s,east);
        float m = max(.0, mip+.28);
        float stepLon = exp2(m)/float(textureSize(uLola,0).x);
        vec2 x = vec2(stepLon/max(.089,length(s.xy)), .0);
        vec2 y = vec2(.0, stepLon*2.);
        float dx = textureLod(uLola,uv+x,m).r - textureLod(uLola,uv-x,m).r;
        float dy = textureLod(uLola,uv-y,m).r - textureLod(uLola,uv+y,m).r;
        float km = 10916.4*stepLon;
        vec3 normal = normalize(s - (dx*east+dy*north) * (.72/km));
        float detail = (1.-smoothstep(2.38,3.45,lod))*smoothstep(-.22,-.051,mu);
        cosine = mix(mu,dot(normal,sun),detail);
        if (mu < .34 && cosine > .0) {
            float h = textureLod(uLola,uv,m).r;
            float t = km;
            for (int i=0; i<7; ++i) {
                vec3 probe = s*(1737.4+h) + sun*t;
                float r = length(probe);
                float obstacle = textureLod(uLola,lunarUv(probe/r),m).r;
                shadow = min(shadow, smoothstep(-.012,.013,(r-1737.4-obstacle)/t));
                t *= 1.68;
            }
            shadow = 1.-(1.-shadow)*detail*(1.-smoothstep(.235,.34,mu));
        }
    }
    light = pow(max(cosine,.0),.445) * shadow;
    return .097 + 1.59 * surface * (.56 + .59*surface);
}
"""


VIEW_LOOKUP = """
#ifdef VIEW_SKY
uniform sampler2D uDetailA, uDetailB;
uniform vec4 uDetailArea;
uniform float uDetailBlend;
#endif
uniform float uSunSize, uSunLight;
uniform vec4 uOccult;
vec4 viewSky(vec3 d) {
    vec4 sky = dome(d);
#ifdef VIEW_SKY
    if (uDetailArea.z > .0) {
        vec2 offset = domeUv(d) - uDetailArea.xy;
        offset.x = fract(offset.x);
        vec2 tile = offset/uDetailArea.zw;
        vec2 seam = min(tile,1.-tile);
        float weight = smoothstep(.0,.038,min(seam.x,seam.y));
        if (weight > .0) {
            vec4 closeUp = mix(textureLod(uDetailA,tile,.0),textureLod(uDetailB,tile,.0),uDetailBlend);
            sky = mix(sky,closeUp,weight);
        }
    }
#endif
    return sky;
}
float flattenSun(vec3 sun) {
    return 1.+.15*(1.-smoothstep(.0,.127,sun.y));
}
// 光球と水面、フレア用の測光で、同じ月の輪郭を使う。
float solarTransmission(vec3 d, float edge) {
    if (uOccult.w<=.0) return 1.;
    vec3 p = d-uOccult.xyz;
    p.y *= flattenSun(uOccult.xyz);
    return smoothstep(uOccult.w-edge,uOccult.w+edge,length(p));
}
float limbDarkening(float r) {
    return .35+.65*sqrt(max(.0,1.-r*r));
}
"""


# 空の描画と光量測定で、雲・山の縁・太陽の見かけの大きさを共有する。
SKY += VIEW_LOOKUP + """
vec3 radiance(vec3 d, bool mirror) {
    vec4 sky = viewSky(d);
    vec3 rgb = sky.rgb;
    float tr = sky.a;
    float low = 1. - smoothstep(.0, .33, uToSun.y);
    float daylight = smoothstep(-.061,.044,uToSun.y);
    float da = length(d - uToSun)*sqrt(.00945/uSunSize);
    vec3 warm = mix(vec3(1.,.945,.834), vec3(1.,.458,.139), low);
    float corona = .213 * exp(-da*7.) + .278*exp(-da*24.) + .49*exp(-da*79.);
    float beam = solarTransmission(d, max(uPixelAngle*.62,uSunSize*.003));
    rgb += warm * corona * (.078+.922*tr) * daylight * uSunLight;
    // 地上の散乱光を少し残す。目に見えない新月を日食の外で黒く描かない。
    float eclipse = 1.-smoothstep(.16,1.,uSunLight);
    if (uOccult.w>.0)
        rgb *= 1.-.81*(1.-smoothstep(.13,.42,uSunLight))*(1.-beam)*tr;
    // 低空の円盤の上下を少しつぶし、周縁を中心より暗く赤くする。
    float lowSun = 1.-smoothstep(.0,.127,uToSun.y);
    vec3 delta = d-uToSun;
    delta.y *= flattenSun(uToSun);
    float radiusSun = length(delta) / uSunSize;
    float feather = clamp(uPixelAngle * .6/uSunSize, .006, .49);
    float sd = 1. - smoothstep(1.-feather,1.+feather,radiusSun);
    float limb = limbDarkening(radiusSun);
    vec3 disk = mix(vec3(1.,.973,.899),vec3(1.,.617,.167),low*low);
    disk *= mix(vec3(1.),vec3(1.15,.84,.57),lowSun);
    disk = mix(disk,vec3(1.34,.766,.273),eclipse);
    rgb += disk * sd * beam * (mirror ? 2.55 : 4.24) * limb * pow(tr,1.24) * smoothstep(-.008,.002,uToSun.y);

    float dm = length(d-uToMoon);
    float radius = uMoonSize;
    float edge = max(radius*.012, uPixelAngle*.62);
    float visible = (1.-smoothstep(radius-edge,radius+edge,dm)) * smoothstep(-.02,.032,uToMoon.y);
    if (visible > .0 && uOccult.w<=.0) {
        vec3 tangent = (d - dot(d,uToMoon)*uToMoon)/radius;
        float z = sqrt(max(.0, 1.-dot(tangent,tangent)));
        vec3 n = normalize(tangent - z*uToMoon);
        float light;
        vec3 albedo = mix(vec3(1.13,.751,.451), vec3(.867,.933,1.025), smoothstep(.0,.31,uToMoon.y));
        float phase = .5-.5*dot(uToSun,uToMoon);
        vec3 al = lunarSurface(n,z,light);
        vec3 earthshine = (.016+.093*(1.-phase))*al;
        vec3 lm = (.15+.77*uNight) * light * al;
        if (uUmbra.w>.0) {
            // 月食。影の中心から月面の各地点までの距離で、太陽の一部だけが
            // 見える半影と、地球の大気を通った赤い光だけが届く本影を描き分ける。
            float distanceM = length(tangent-uUmbra.xyz);
            float rim = uEarthRadius-uUmbra.w;
            float f = smoothstep(rim-.026,uEarthRadius+uUmbra.w,distanceM);
            float direct = pow(f,.72);
            float edgeLight = pow(clamp(distanceM/rim,.0,1.),2.8);
            vec3 copper = mix(vec3(.155,.016,.004),vec3(1.26,.303,.083),edgeLight);
            vec3 lightColor = vec3(direct)+copper*(1.-smoothstep(.0,.32,f));
            // 影から抜ける縁の薄い青み。
            lightColor += vec3(.019,.059,.108)*exp(-pow(abs(f-.062)*17.,2.));
            lm *= lightColor;
            earthshine *= .48+.52*direct;
        }
        vec3 dim = rgb*(1.-uNight*.12) + vec3(.51,.665,.928)*earthshine*uNight;
        rgb = mix(rgb, albedo*lm + dim, visible*tr);
    }
    rgb += vec3(.44,.64,.98)*uMoonLight*(.073*exp(-dm*8.)+.289*exp(-dm*57.))*(.35+.65*tr);
    return rgb * mix(1.,.77,smoothstep(.0,.18,-d.y));
}
"""


SKY_FS = """#version 330 core
#define VIEW_SKY
in vec2 vNdc;
uniform mat3 uViewRay;
uniform float uNight, uAlpha;
layout(location=0) out vec4 o;
layout(location=1) out vec4 oNrm;
""" + SKY + """
void main() {
    vec3 d = normalize(uViewRay * vec3(vNdc,1.));
    o = vec4(radiance(d, false),uAlpha);
    oNrm = vec4(.0);
}
"""


METER_FS = """#version 330 core
#define VIEW_SKY
in vec2 vUv;
uniform vec3 uToSun;
uniform mat3 uProject;
uniform sampler2D uDepth;
out vec4 o;
""" + LOOKUP + VIEW_LOOKUP + """
// 太陽の円盤を 32×32 に切り出し、建物・枝葉の深度をピクセル間で補間。
// 最終 mip の RGBA は重心の分子、受光量、遮られていない時の光量。
float freeAt(ivec2 p, ivec2 size) {
    if (any(lessThan(p,ivec2(0))) || any(greaterThanEqual(p,size))) return .0;
    return step(.99999994,texelFetch(uDepth,p,0).r);
}
void main() {
    vec2 q = 2.*vUv-1.;
    float w = (1.-smoothstep(.965,1.034,length(q))) * limbDarkening(length(q));
    vec3 x = normalize(vec3(uToSun.z,.0,-uToSun.x));
    vec3 y = cross(uToSun,x);
    vec3 d = normalize(uToSun + uSunSize*(x*q.x + y*q.y/flattenSun(uToSun)));
    vec3 clip = uProject*d;
    vec2 uv = .5+.5*clip.xy/clip.z;
    ivec2 size = textureSize(uDepth,0);
    vec2 pixel = uv*vec2(size)-.5;
    ivec2 p = ivec2(floor(pixel));
    vec2 f = fract(pixel);
    float v = mix(mix(freeAt(p,size),freeAt(p+ivec2(1,0),size),f.x),
                  mix(freeAt(p+ivec2(0,1),size),freeAt(p+ivec2(1,1),size),f.x),f.y);
    float beam = w*v*pow(clamp(viewSky(d).a,.0,1.),1.24)*smoothstep(-.004,.006,d.y);
    beam *= solarTransmission(d,uSunSize*.032);
    o = vec4(beam*uv,beam,w);
}
"""


STAR_COLOR = """
vec3 starColor(float bv) {
    vec3 tint = mix(vec3(.598,.757,1.16),vec3(1.039,1.,.958),smoothstep(-.26,.45,bv));
    return mix(tint,vec3(1.31,.758,.381),smoothstep(.46,1.77,bv));
}
"""


STAR_VS = """#version 330 core
#define VIEW_SKY
in vec3 aDir;
in float aMag, aBV;
uniform mat3 uRotation;
uniform mat4 uVP;
uniform float uTime, uStrength, uScale, uDark, uLimit;
uniform int uPlanetCount;
uniform vec3 uToMoon;
uniform float uMoonSize;
out vec3 vLight;
out float vWidth;
out float vSpike;
""" + LOOKUP + VIEW_LOOKUP + STAR_COLOR + """
void main() {
    vec3 n = uRotation*aDir;
    vec4 p = uVP * vec4(n, .0);
    gl_Position = vec4(p.xy, .99*p.w, p.w);
    gl_PointSize = 1.;
    vLight = vec3(.0);
    vWidth = 1.;
    vSpike = .0;
    if (n.y < .018 || p.w <= .0 || abs(p.x) > p.w*1.05 || abs(p.y)>p.w*1.05) return;
    bool planet = gl_VertexID < uPlanetCount;
    float trans = viewSky(n).a;
    float bright = min(6.,exp2(-.725*(aMag-1.)));
    float haze = smoothstep(.04, .68, n.y);
    float extinct = smoothstep(.013, .22, n.y) * (.32+.68*haze);
    float dm = length(n-uToMoon);
    float visibility = smoothstep(uMoonSize, uMoonSize*1.3, dm)*(1.-.84*exp(-dm*5.));
    float twinkle = sin(759.*aDir.x + uTime * (2.1+2.7*abs(aDir.z))) * .46
                  + sin(127.*aDir.z + uTime * (4.1+2.6*aDir.y))*.38;
    vec3 tint = starColor(aBV);
    float fade = mix(.007,.106,smoothstep(-3.,6.8,aMag));
    float twilight = smoothstep(fade,fade+.102,uDark);
    float faint = 1.-smoothstep(uLimit-.38,uLimit+.45,aMag);
    float magnitude = min(4.35,.039 + bright*1.51)*twilight*faint;
    if (planet) twinkle *= .07;
    vLight = tint * uStrength * extinct * trans * trans * visibility * magnitude
           * (1. + twinkle*(.17 + .34*(1.-haze)));
    vSpike = (1.-smoothstep(-1.46,1.72,aMag))*.13;
    vWidth = (.536+.687*sqrt(bright))*uScale;
    gl_PointSize = ceil(max(5., (10.+31.*vSpike)*vWidth));
    vWidth = gl_PointSize / vWidth;
}
"""

STAR_FS = """#version 330 core
in vec3 vLight;
in float vWidth;
in float vSpike;
layout(location=0) out vec4 o;
layout(location=1) out vec4 n;
void main() {
    vec2 p = (gl_PointCoord.xy-.5)*vWidth;
    float r = dot(p,p);
    float spoke = exp(-min(abs(p.x),abs(p.y))*4.4) + .39*exp(-abs(abs(p.x)-abs(p.y))*4.3);
    float glow = exp(-.97*r) + .105*exp(-.148*r) + vSpike*spoke*exp(-.089*r);
    o = vec4(vLight*glow, .0);
    n = vec4(.0);
}
"""


# 長時間露光風の軌跡。現在の恒星を地軸のまわりで過去の方向へ戻す。
# 地上や月は現在のままにして、雲と地平線が遮るところでは星の光を消す。
TRAIL_VS = """#version 330 core
#define VIEW_SKY
in vec3 aDir;
in float aMag,aBV;
uniform mat3 uRotation, uProject;
uniform vec3 uToMoon, uToSun, uPole;
uniform vec2 uSize;
uniform float uMoonSize, uScale, uLimit, uStrength, uArc;
uniform int uSegments, uPlanetCount;
out vec3 vColor;
noperspective out float vDistance;
""" + LOOKUP + VIEW_LOOKUP + STAR_COLOR + """
vec3 earlier(vec3 n,float c,float s) {
    return n*c + cross(uPole,n)*s + uPole*(dot(uPole,n)*(1.-c));
}
void main() {
    float t = float(gl_VertexID/2)/float(uSegments);
    float c = cos(uArc*t), s = sin(uArc*t);
    vec3 dir = earlier(uRotation*aDir,c,s);
    vec3 p = uProject*dir;
    vec3 tangent = uProject*cross(uPole,dir);
    vec2 axis = uSize*(tangent.xy*p.z-p.xy*tangent.z);
    vec2 side = normalize(vec2(-axis.y,axis.x)+vec2(1e-9));
    float light = exp2(-.704*(max(-.5,aMag)-1.));
    float width = (.422+.392*sqrt(light))*uScale;
    vDistance = (gl_VertexID & 1)==0 ? -2.64 : 2.64;
    p.xy += side*2.*vDistance*width*p.z/uSize;
    gl_Position = vec4(p.xy,.99*p.z,p.z);
    vColor = vec3(.0);
    if (gl_InstanceID < uPlanetCount || dir.y < .0 || p.z <= .0 ||
            any(greaterThan(abs(p.xy),vec2(p.z*1.06)))) return;
    float dark = smoothstep(.04,.152,-earlier(uToSun,c,s).y);
    float extinction = smoothstep(.016,.218,dir.y)*(.41+.59*smoothstep(.014,.57,dir.y));
    float radius = length(dir-uToMoon);
    float visible = smoothstep(uMoonSize,uMoonSize*1.25,radius)*(1.-.75*exp(-radius*6.));
    float trans = viewSky(dir).a;
    float gain = min(1.8,pow(light,.79))*(1.-smoothstep(uLimit-.75,uLimit+.19,aMag));
    float tail = (.4+.6*(1.-t*t))*smoothstep(.0,.035,1.-t);
    vec3 tint = starColor(aBV);
    vColor = tint*tint*gain*uStrength*visible*trans*trans*extinction*tail*dark;
}
"""

TRAIL_FS = """#version 330 core
in vec3 vColor;
noperspective in float vDistance;
layout(location=0) out vec4 o;
layout(location=1) out vec4 n;
void main() {
    float halo = exp(-vDistance*vDistance);
    o = vec4(vColor*(halo+.058*sqrt(halo)),.0);
    n = vec4(.0);
}
"""
