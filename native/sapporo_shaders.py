"""札幌都心の高画質描画。shaders.py から各パスの GLSL に取り込む。"""

import seasons

MATERIALS = seasons.LEAVES + """
uniform int uProp;
uniform int uUnderCount;
uniform vec4 uUnderCar[24];

float vehicleContact(vec3 p) {
    float shade = .0;
    for (int i=0; i<12; ++i) {
        if (i>=uUnderCount) break;
        vec4 frame = uUnderCar[i*2];
        vec2 d = p.xz-frame.xy;
        if (dot(d,d)>65.) continue;
        vec4 dims = uUnderCar[i*2+1];
        vec2 q = abs(vec2(dot(d,frame.zw),dot(d,vec2(-frame.w,frame.z))))-dims.xy;
        float base = length(max(q+.17,.0))+min(.0,max(q.x,q.y))-.17;
        float under = 1.-smoothstep(-.42,.29,base);
        vec2 tire = (q+vec2(dims.z,.076))*vec2(.93,1.41);
        float mark = 1.-smoothstep(.04,.35,length(tire));
        shade = max(shade, (.46*under+.51*mark)*(1.-smoothstep(.44,1.26,abs(p.y-dims.w))));
    }
    return shade;
}

// ガラスとクリア塗装に付いた雨粒。画面に固定せず、面の上で水滴だけをゆっくり滑らせる。
vec3 raindrops(vec3 n, vec3 p, float px, out float glint) {
    vec3 facing = abs(n);
    bool above = facing.y > max(facing.x,facing.z);
    vec3 t = !above && facing.x>facing.z ? vec3(.0,.0,1.) : vec3(1.,.0,.0);
    vec3 b = above ? vec3(.0,.0,1.) : vec3(.0,1.,.0);
    vec2 uv = vec2(dot(t,p),dot(b,p));
    vec2 q = uv*29.;
    float slip = hash(vec2(floor(q.x),.31));
    if (!above && slip > .77) q.y += uTime * (.31+1.8*slip);
    vec2 id = floor(q);
    float h = hash(id+3.324);
    vec2 d = fract(q)-(.23+.54*vec2(hash(id),hash(id+.418)));
    d.y *= above ? 1. : (slip>.77 ? .55 : .846);
    float r = length(d);
    float size = mix(.047,.163,h*h);
    float aa = max(.012,px*14.);
    float bead = (1.-smoothstep(size-aa,size+aa,r))*(1.-smoothstep(.003,.0105,px))*uWet;
    bead *= min(1.,size/aa);
    vec2 slope = d*bead/size;
    glint = bead*(.26+.74*smoothstep(.0,.46,d.y/size));
    vec3 normal = t*slope.x + b*slope.y;
    return normalize(n+.378*(normal-n*dot(n,normal)));
}

// 模様は世界座標のメートル単位。線の幅が画素を下回ると面積に応じて効きを弱める。
float jointMask(float distanceM, float widthM, float pixelM) {
    float e = max(.001, pixelM);
    return (1. - smoothstep(max(.0, widthM - .45 * e), widthM + .55 * e, distanceM))
        * min(1., 2. * widthM / e);
}

// 駅舎の軸に沿った東西・南北。南口広場と天窓の目地を同じ向きにする。
vec2 stationAxis(vec2 p) {
    return vec2(dot(p,vec2(.98294,-.18395)),dot(p,vec2(-.18395,-.98294)));
}

// アピアドーム。勾配の異なる側面を、裾と天窓それぞれの楕円に沿って分割。
// 手前のサッシと、奥の斜材・照明を分け、見る方向で重なり方が変わるようにする。
void atrium(vec3 n, vec3 v, float px, inout vec3 alb, inout vec3 mat,
            inout vec3 glow, inout float pane, inout float sash, inout vec3 glassN) {
    vec2 q = stationAxis(vPos.xz) + vec2(32.02,56.5);
    float h = vPos.y-1.01;
    float f = clamp(h/(8.89 + .38*clamp(q.y+2.,-10.3,10.3)),.0,1.);
    vec2 ring = (q+vec2(.0,2.04*f))/mix(vec2(9.84,14.1),vec2(6.,10.3),f);
    float s = atan(ring.y,ring.x) * (44./6.2831853);
    vec2 uv = vec2(s,h*.761);
    vec2 edge = abs(fract(uv+.5)-.5);
    float w = jointMask(edge.x,.017,px*.795);
    float crossBar = jointMask(edge.y,.018,px*.76);
    float sill = jointMask(abs(h),.068,px);
    float rim = jointMask(abs(vPos.y - (9.93+.384*(q.y+2.04))),.065,px);
    float line = max(max(w,crossBar),max(sill,rim));
    vec3 metal = vec3(.51,.56,.59)*(.90+.15*hash(floor(uv)));
    mat = vec3(.285,.073,.63);
    if (h<.0) {
        float level = jointMask(abs(h+.82),.043,px);
        alb = mix(vec3(.346,.362,.38),vec3(.144,.166,.186),max(w,level));
        glow = vec3(.97,.678,.35)*(.102*exp(h*3.)+level*.34);
        return;
    }
    vec3 tangent = normalize(vec3(-n.z,.0,n.x));
    vec2 view = vec2(dot(tangent,v),-v.y) / max(.27,dot(n,v));
    vec2 inside = uv+view*.326;
    float brace = jointMask(abs(fract(inside.x+inside.y*.5+.5)-.5),.021,px);
    float rail = jointMask(abs(fract(inside.y+.52)-.5),.035,px);
    float d = max(brace,rail);
    vec2 id = vec2(mod(floor(s),44.),floor(uv.y));
    pane = 1.-line;
    sash = line;
    vec3 inner = mix(vec3(.092,.147,.168),vec3(.237,.335,.39),hash(id+14.)*.58);
    alb = mix(mix(inner,vec3(.34,.405,.42),d),metal,line);
    vec2 tilt = (fract(uv)-.5)*.008+(vec2(hash(id),hash(id+.24))-.5)*.009;
    glassN = normalize(n+tangent*tilt.x+vec3(.0,tilt.y,.0));
    float pool = exp(-.39*h) * (.55+.45*pow(abs(cos((inside.x-.5)*1.570796)),5.));
    float uplight = .87*pool+.062+.28*rail+.27*exp(-abs(f-1.)*15.);
    glow = mix(vec3(1.,.633,.315)*uplight+vec3(.076,.133,.217)*(.53+.47*f),
               metal*.227,line)*(1.-.63*brace);
}

void plaza(vec2 p, float px, inout vec3 alb, inout vec3 bump, inout float rough, inout vec3 glow) {
    vec2 q = stationAxis(p)+vec2(32.02,56.5);
    // 陸地のうち、駅前広場の敷地に限って石を張る。車道・歩道・植込みは対象外。
    float region = 1.-smoothstep(.976,1.,max(abs(q.x)/34.5,abs(q.y+5.5)/34.));
    if (region<=.0) return;
    vec2 uv = q/vec2(.88,.65);
    vec2 id = floor(uv);
    vec2 seam = fract(uv+.5)-.5;
    float line = jointMask(min(abs(seam.x),abs(seam.y)),.0064,px*1.42);
    vec2 bands = abs(fract(uv/6.+.5)-.5);
    float frame = jointMask(min(bands.x,bands.y),.0167,px*.21);
    float grain = (noise3(vPos*119.)-.5)*(1.-smoothstep(.003,.024,px));
    vec3 stone = mix(vec3(.646,.594,.526),vec3(.692,.681,.635),hash(id+.33));
    stone *= (.947+.104*hash(id)+.262*grain)*(1.-line*.6)*(1.-.235*frame);
    float r = length(q/vec2(9.8,14.05))-1.;
    float skirt = 1.-smoothstep(.057,.084,r);
    stone *= 1.-.24*skirt;
    alb = mix(alb,stone,region);
    rough = mix(rough,.468+.181*line-.101*frame,region);
    bump.xy = mix(bump.xy,vec2(.061*grain)+.146*line*sign(seam),region);
    glow += vec3(1.,.612,.27)*.24*exp(-max(.0,r)*6.)*region;
}

// 指に触れる距離では樹皮の割れ目、剝がれた明るい面、白い幹の横長の皮目も見せる。
vec3 trunk(vec3 n, float px, inout vec3 alb) {
    float detail = 1.-smoothstep(.012,.043,px);
    if (detail < .001) return n;
    vec3 p = vPos*vec3(21.,2.7,21.);
    float warp = noise3(p*.5)-.5;
    float ridge = noise3(p+warp);
    float pore = noise3(p*vec3(4.1,6.5,4.1)+1.7*warp);
    float crack = smoothstep(.71,.82,ridge+.28*pore);
    float birch = smoothstep(.40,.51,vCol.r);
    float strips = noise3(p*vec3(.81,60.,.81));
    float dotter = smoothstep(.71,.83,.84*strips+.16*ridge);
    float plate = smoothstep(.28,.89,pore);
    float humidity = 1.-.34*smoothstep(.55,.88,warp+.5);
    vec3 dry = vec3(.851+.36*plate-.4*crack);
    vec3 pale = vec3(1.23,1.216,1.19) * (1.-.726*dotter+.12*(strips-.5));
    alb *= mix(vec3(1.),mix(dry,pale,birch)*humidity,detail);
    vec3 bitan = normalize(vec3(-n.z,.0,n.x)+vec3(.00001));
    vec3 grain = bitan*((pore-.47)*.51+crack*.17)+vec3(.0,(strips-.5)*.21,.0);
    return normalize(n+detail*grain);
}

vec3 parkFinish(vec3 n, inout vec3 albedo, inout vec3 mat, float px) {
    if (uProp == 3) {
        vec2 tangent = normalize(vec2(-n.z,n.x) + 1e-5);
        float s = dot(vPos.xz,tangent);
        float rain = vnoise(vec2(s*3.84,vPos.y*.41));
        float core = vnoise(vec2(s*11.6,vPos.y*1.79));
        float grain = (noise3(vPos*62.)-.5)*(1.-smoothstep(.02,.13,px));
        albedo *= (.868+.10*rain+.089*core+.185*grain) * (.82+.18*smoothstep(-1.,.0,n.y));
        return normalize(n+vec3(tangent.x,.0,tangent.y)*(.057*grain));
    }
    // 石の笠と縦の面。水盤の円周に沿って継ぎ目を置き、縁の内側だけ濡らす。
    if (uProp == 1) {
        vec4 b = nearestBasin(vPos);
        if (b.w <= .0) return n;
        vec2 radius = vPos.xz-b.xz;
        float r = length(radius);
        vec2 radial = radius/max(.001,r);
        float sections = b.w > 4.58 ? 32. : 24.;
        float radiusStep = b.w * 6.2831853 / sections;
        float segment = atan(radius.y,radius.x+.0001)*.15915494*sections;
        float edge = (fract(segment+.5)-.5)*radiusStep;
        float joint = jointMask(abs(edge),.009,px);
        float grit = noise3(vPos*33.)*.47 + noise3(vPos*115.)*.53;
        float flecks = smoothstep(.601,.78,grit)*(1.-smoothstep(.005,.065,px));
        float stone = .982 + .146*(hash(vec2(floor(segment),b.w))-.5);
        stone += .17*(vnoise(vPos.xz*.49)-.5) - .44*joint - .32*flecks;
        float wet = smoothstep(-.07,.17,b.w-r+.13) * (1.-smoothstep(.20,.47,vPos.y-b.y));
        float band = 1.-smoothstep(.0,.163,abs(vPos.y-b.y));
        albedo *= vec3(.89,.907,.96) * stone * (1.-.27*wet-.143*band);
        mat = vec3(.46-.23*wet, .055, .0);
        vec3 tangent = vec3(-radial.y,.0,radial.x);
        return normalize(n-tangent*sign(edge)*joint*.32+tangent*(grit-.5)*.082);
    }
    if (uProp == 2 && vUv.y >= -.02) {
        float y = clamp(vUv.y,.0001,7.9999);
        if (y <= 4.5) y = min(y,3.9999);
        float board = floor(y);
        float edge = (fract(y+.5)-.5)*.115;
        float side = (board <= 3. && abs(n.y) < .7) || (board >= 4. && abs(n.y)>.7) ? .0 : 1.;
        float seam = jointMask(abs(edge),.0048,px) * side;
        float u = vUv.x, v = y + (vnoise(vec2(4.*u,y*1.4))-.5)*.11;
        float wood = vnoise(vec2(1.6*u,13.*v))*.57+vnoise(vec2(7.7*u,41.*v))*.43;
        float grain = sin(53.*v + 5.*wood + .32*sin(4.*u)) * (1.-smoothstep(.001,.018,px));
        float tone = .96 + .164*(hash(vec2(board,21.))-.5) + .38*(wood-.5) + .071*grain;
        albedo = mix(albedo,vec3(.596,.357,.193),.77) * tone * (1.-seam*.78);
        float screw = length(vec2(abs(u-.85)-.7,(fract(y)-.5)*.115));
        float metal = jointMask(screw,.0075,px)*side;
        albedo = mix(albedo,vec3(.22,.23,.25),metal);
        mat = mix(vec3(.440,.042,.0),vec3(.26,.12,.72),metal);
        vec3 across = dFdx(y)*cross(dFdy(vPos),n) + dFdy(y)*cross(n,dFdx(vPos));
        vec3 up = abs(n.y)>.7 ? normalize(across+vec3(1e-9)) : vec3(.0,-1.,.0);
        return normalize(n + up*(.24*sign(edge)*seam+.038*(wood-.5)));
    }
    return n;
}

vec3 buildingFinish(vec3 n, int finish, float seed, float px, float dist,
                    vec3 material, inout vec3 albedo) {
    float detail = 1. - smoothstep(65., 260., dist / max(uDetail, .4));
    if (detail <= .0) return n;
    bool roof = abs(n.y) > .52;
    vec3 along = normalize(vec3(-n.z, .0, n.x) + vec3(1e-5, .0, .0));
    if (abs(n.y) > .99) along = vec3(1.,.0,.0);
    vec3 up = normalize(cross(along, n));
    vec2 p = vec2(dot(vPos, along), dot(vPos, up));
    vec2 gradient = vec2(0.);
    float mult = 1.;
    float grain = vnoise(p * 14.3) * .7 + vnoise(p * 39.1 + 25.) * .3 - .5;
    grain *= 1. - smoothstep(.025, .11, px);
    if (finish == 4 && uMode == 2) {
        // 庁舎のれんが。sapporo._brickwork の 24 × 8 cm の目地と 7/15 枚のずれに合わせる。
        vec2 q = vUv * vec2(276., 208.);
        q.x -= mod(floor(q.y), 2.) * (7./15.);
        vec2 edge = (fract(q + .5) - .5) * vec2(.24, .08);
        vec2 mortar = vec2(jointMask(abs(edge.x), .009, px), jointMask(abs(edge.y), .0065, px));
        mult += grain * .23 - .14 * max(mortar.x, mortar.y);
        mult *= .92 + .15 * vnoise(p * .48) + .04 * vnoise(p * vec2(6.1,.7));
        gradient = sign(edge) * mortar * .32 + vec2(grain, -grain) * .12;
    } else if (material.b > .24) {
        // 緑青の銅板とアルミの方立。大きな色むら、圧延方向の細い筋。
        float patina = vnoise(p * vec2(1.5, .68) + seed) * .73 + vnoise(p * 7.3) * .27;
        if (finish == 4 && albedo.g > albedo.r * 1.14) {
            albedo = mix(albedo, albedo * vec3(.62, 1.02, 1.07), smoothstep(.25,.76,patina) * detail);
            mult = .78 + .38 * patina + grain * .15;
        } else {
            float lines = vnoise(p * vec2(122., 1.4) + 28.) - .5;
            mult = .966 + .08 * patina + lines * .18 * (1. - smoothstep(.003, .014, px));
        }
        gradient = vec2(grain, grain * .25) * .087;
    } else if (finish == 3 && !roof) {
        // 時計台の下見板と塗装木枠。物理的な重ね張りの間に細い木目を通す。
        float fibers = vnoise(p * vec2(1.2, 55.) + 11.) - .5;
        float board = fract((vPos.y - .012) / .175);
        float lower = (1. - smoothstep(.01, .36, board)) * (1. - smoothstep(.05,.16,px));
        mult += (.11 * fibers + grain * .05) * (1. - smoothstep(.006,.032,px)) - lower * .065;
        gradient.y = lower * .09;
    } else if (!roof && (finish == 2 || finish == 1) && material.x >= .35) {
        // 研磨した石や外壁パネル。目地の内側の面取りを太陽の方向に合わせて照らす。
        vec2 sizeM = finish == 2 ? vec2(1.54, .76) :
            (seed < .33 ? vec2(.46, .23) : seed < .7 ? vec2(1.20, .60) : vec2(2., 1.));
        vec2 cell = (p + vec2(seed * 83., .0)) / sizeM;
        vec2 edge = (fract(cell + .5) - .5) * sizeM;
        vec2 seams = vec2(jointMask(abs(edge.x), .011, px), jointMask(abs(edge.y), .010, px));
        float tile = hash(floor(cell) + seed * 70.) - .5;
        float weathering = smoothstep(.57, .87, vnoise(p * vec2(3.1, .19) + seed * 26.));
        mult += tile * .067 * (1. - smoothstep(.18, .59, px)) + .12 * grain;
        mult -= max(seams.x, seams.y) * .29 + .068 * weathering;
        gradient = sign(edge) * seams * .21 + vec2(grain, -grain) * .057;
    } else if (roof && material.x > .35) {
        float coat = vnoise(p * vec2(2., .39));
        mult += .12 * (coat - .5) + .15 * grain;
        gradient = vec2(grain, -grain) * .11;
    }
    albedo *= mix(1., mult, detail);
    return normalize(n - (along * gradient.x + up * gradient.y) * detail);
}

vec3 cityDiffuse(vec3 albedo, vec3 n, vec3 v, float sh, float sky, vec3 bounce, bool leaf) {
    // 面に届く直射・天空・周囲からの光を線形の強さに近い値で足してから表示色へ戻す。
    float up = clamp(n.y * .5 + .5, .0, 1.);
    float nl = dot(n, uSunDir);
    float direct = max(.0, nl);
    vec3 tint = mix(vec3(.93, 1., 1.06), vec3(1.), uOvercast);
    if (leaf) {
        direct = clamp(nl * .60 + .40, .0, 1.);
        sky = mix(sky, .88, .37);
        albedo *= vec3(.91, .96, 1.06);
    }
    vec3 irradiance = tint * uAmb * uAmb * (.55 + .92 * sky) * (.71 + .39 * up);
    vec3 ground = mix(uSunCol, uAmb, .35 + .48 * uOvercast);
    irradiance += bounce * ground * (.33 - .16 * up) * (1. + .36 * uSnow);
    irradiance += uSunCol * uSunCol * direct * sh * mix(1.07, .54, uOvercast);
    if (leaf) {
        float back = pow(max(.0, dot(-v, uSunDir)), 3.);
        irradiance += uSunCol * vec3(.75, .86, .19) * sh * (back + .09) * (1. - uOvercast);
    }
    return albedo * sqrt(max(irradiance, .0));
}

vec3 cityNight(vec3 alb, vec3 n, float sky, float sh, float hag, float hb,
               int finish, vec3 lamp, vec3 area, vec3 emission) {
    // 夜も青い天空光と周囲の照明の色を分ける。地面から離れるほど街明かりが弱くなる。
    float up = max(n.y, .0);
    float nearGround = exp(-max(hag, .0) / 23.);
    vec3 moon = vec3(.094,.131,.208) * (.66 + .38 * up) * (.54 + .46 * sky);
    moon += vec3(.043,.061,.10) * sh * max(dot(n, uSunDir), .0) * (1. - uOvercast);
    vec3 local = (vec3(.078,.057,.046) + area * .58) * (.36 + .64 * nearGround);
    if (finish == 2 || finish == 6) {
        // 駅舎の軒下から上へ漏れる照明と入口の光。
        float band = .0;
        if (finish == 2) {
            band = .27 * exp(-abs(hb - 11.2) * .42) + .19 * exp(-abs(hb - 23.7) * .49)
                   + .16 * exp(-abs(hb - 40.1) * .75);
        }
        local += vec3(1.,.74,.46) * (.52 * band + .21 * exp(-abs(hb - 3.) * .18)) * (1. - .72 * up);
    } else if (finish == 3 || finish == 4) {
        float spots = .52 + .48 * pow(.5 + .5 * cos(dot(vPos.xz, vec2(.81,.56))), 2.);
        local += vec3(1., .73, .40) * spots * exp(-max(hb, .0) / 17.) * (1. - .41 * up) * .56;
    } else if (finish == 5) {
        local += vec3(.48,.26,.08) * (1. - smoothstep(95., 145., hag));
    }
    return alb * (moon + local + lamp) + emission;
}
"""

# 画面外の反射。座標系、格子と三角形のレイアウトは reflection_grid.py と同じ。
REFLECTIONS = seasons.LEAVES + """
uniform mat3 uViewRay;
uniform vec3 uCityGrid, uCityAmb, uCitySnow;
uniform vec2 uCityGround;
uniform vec4 uCityBounds, uCityRange;
uniform ivec4 uCityLayers;  // 建物、木、窓、地形
uniform bool uCityCars;
uniform sampler2D uCells, uRefs, uFaces, uCityFac, uCityLight;
uniform int uCityRow;
uniform sampler2DShadow uCityShadow;
uniform mat4 uCityLightVP;
uniform float uCityBias;

ivec2 faceUV(int index) { return ivec2((index % 512) * 5, index / 512); }
vec3 faceColor(float rgb) {
    int i = int(rgb);
    return vec3(i >> 16, (i >> 8) & 255, i & 255) / 255.0;
}
vec4 cityStyle(int i) {
    return texelFetch(uCityFac, ivec2(i % 1024, i / 1024), 0);
}
vec4 cityLight(vec3 p) {
    vec2 uv = vec2(p.x - uCityBounds.x, uCityBounds.w + p.z) / (uCityBounds.zw - uCityBounds.xy);
    vec4 lm = textureLod(uCityLight, uv, 0.0);
    return vec4(lm.rgb * lm.rgb, lm.a * 255.0 / uCityGround.y - uCityGround.x);
}
float cityShadow(vec3 p, vec3 n) {
    if (uCityBias < 0.0) return 1.0;
    vec3 q = (uCityLightVP * vec4(p + n * .25, 1.0)).xyz * .5 + .5;
    if (any(lessThan(q, vec3(0.))) || any(greaterThan(q, vec3(1.)))) return 1.0;
    return textureLod(uCityShadow, q - vec3(.0,.0,uCityBias), 0.);
}

vec4 cityRef(int j) { return texelFetch(uRefs, ivec2(j % 2048, j / 2048), 0); }
// 反射の中でも立ち木の裏の空や壁を葉の隙間から見せる。
// 1 数値の下位から順に広葉樹、落葉後、針葉樹。形は foliage.template と共通。
int branchField(ivec3 p, int shift) {
    int j = p.x + 96*(p.y + 96*p.z);
    ivec2 uv = ivec2((j >> 2) & 2047, (j >> 13) + textureSize(uRefs,0).y - 108);
    int bits = int(texelFetch(uRefs, uv, 0)[j & 3]);
    return (bits >> shift) & 255;
}
void cityTree(ivec2 uv, int id, vec3 d, vec3 invR, vec3 dir,
              inout float t, inout vec2 bary, inout int hit) {
    vec4 c = texelFetch(uFaces, uv + ivec2(2,0), 0);
    vec4 top = texelFetch(uFaces, uv + ivec2(3,0), 0);
    // 根元から枝の始点まで。幹が傾いていても、反射の足元を路面に合わせる。
    vec3 axis = top.xyz - c.xyz;
    vec3 a = d - c.xyz;
    vec2 lean = axis.xz / max(.01,axis.y);
    vec2 l = a.xz - a.y*lean, u = dir.xz - dir.y*lean;
    float ll = max(.000001,dot(u,u)), mid = -dot(l,u)/ll;
    if (mid > .0 && mid-c.w < t) {
        vec2 offset = l+mid*u;
        float q = c.w*c.w - dot(offset,offset);
        float h = a.y + mid*dir.y;
        if (q >= .0 && h >= -.03 && h <= axis.y + .12) {
            float s = mid-sqrt(q/ll);
            if (s > .06 && s < t) { t=s; hit=id; bary=vec2(-1.,0.); }
        }
    }
    vec3 delta = d*invR, v = dir*invR;
    float scale = inversesqrt(dot(v,v));
    v *= scale;
    float center = -dot(delta,v);
    vec3 foot = delta+center*v;
    float rr = 1.4*1.4 - dot(foot,foot);
    if (rr < .0 || center+1.4 <= .0 || (center-1.4)*scale >= t) return;
    float span = sqrt(rr);
    vec2 turn = texelFetch(uFaces,uv+ivec2(4,0),0).xy;
    mat2 rot = mat2(turn.x,-turn.y,turn.y,turn.x);
    foot.xz = rot*foot.xz;
    v.xz = rot*v.xz;
    int shift = top.w>.5 ? 16 : (uSeason.z>.56 ? 8 : 0);
    float first = max(-span,.061/scale-center);
    float last = 36.*min(span,t/scale-center);
    vec3 pos = foot*36.+48.;
    float k = first*36.;
    for (int j=0; j<32 && k<last; ++j) {
        ivec3 voxel = ivec3(floor(pos + v*k));
        int code = 21;
        if (all(greaterThanEqual(voxel,ivec3(0))) && all(lessThan(voxel,ivec3(96))))
            code = branchField(voxel,shift);
        if (code < 16) {
            t = (center+k/36.)*scale;
            hit = id; bary = vec2(float(code),top.w);
            break;
        }
        k += max(.80, float(code-16)*.2 - .65);
    }
}
vec3 carLocal(vec3 d, vec4 axis) {
    vec2 q = mat2(axis.x,-axis.y,axis.y,axis.x)*d.xz;
    return vec3(q.x, d.y-dot(q,axis.zw), q.y);
}
// 水たまりと店先のガラスのための車両。下半分・窓・屋根を別々に交差判定する。
void cityCar(ivec2 uv, int id, vec3 delta, vec3 dim, vec3 dir,
             inout float t, inout vec2 bary, inout int hit) {
    vec4 axis = texelFetch(uFaces, uv + ivec2(2,0), 0);
    vec3 p = carLocal(delta,axis);
    if (all(lessThan(abs(p.xz),dim.xz+.10)) && p.y>=.06 && p.y<dim.y+.1) return;
    vec3 v = carLocal(dir,axis);
    vec3 inv = mix(vec3(-1.),vec3(1.),step(vec3(0.),v))/max(abs(v),vec3(1.e-7));
    vec3 mn = (vec3(-dim.x,.105,-dim.z)-p)*inv, mx = (dim-p)*inv;
    vec3 near = min(mn,mx), far = max(mn,mx);
    float a = max(.061,max(near.x,max(near.y,near.z)));
    float b = min(t,min(far.x,min(far.y,far.z)));
    if (a >= b) return;
    float belt = texelFetch(uFaces,uv+ivec2(4,0),0).x;
    float level = (belt-p.y)*inv.y;
    float floorT = v.y > .0 ? a : max(a,level);
    float s = t;
    if (floorT < (v.y>.0 ? min(b,level) : b)) s=floorT;
    if (p.y+v.y*a > belt || p.y+v.y*b > belt) {
        vec4 windows = texelFetch(uFaces,uv+ivec2(3,0),0);
        if (dim.y>2.6) windows.xz = vec2(-dim.x);
        vec2 tilt = (windows.zw-windows.xy)/max(.1,dim.y-belt);
        vec2 dq = (v.x-v.y*tilt)*vec2(1.,-1.);
        vec2 target = (windows.xy+tilt*(p.y-belt)-p.x)*vec2(1.,-1.);
        vec2 roots = target*mix(vec2(-1.),vec2(1.),step(vec2(0.),dq))/max(abs(dq),vec2(1.e-7));
        vec2 lo = mix(vec2(-1.e6),roots,step(vec2(0.),dq));
        vec2 hi = mix(roots,vec2(1.e6),step(vec2(0.),dq));
        float first=max(a,max(lo.x,lo.y)), last=min(b,min(hi.x,hi.y));
        if (v.y>.0) first=max(first,level); else last=min(last,level);
        if (first<last) s=min(s,first);
    }
    if (s < t) { t=s; hit=id; bary=vec2(.0); }
}
void cityTest(int id, vec3 origin, vec3 dir, inout float t, inout vec2 bary, inout int hit) {
    ivec2 uv = faceUV(id);
    vec3 a = texelFetch(uFaces, uv, 0).xyz;
    vec4 b = texelFetch(uFaces, uv + ivec2(1, 0), 0);
    vec3 d = origin - a;
    if (b.w < .0) {
        if (b.w< -1.5) {
            if (uCityCars) cityCar(uv,id,d,b.xyz,dir,t,bary,hit);
        } else if (uCityLayers.y != 0) cityTree(uv,id,d,b.xyz,dir,t,bary,hit);
        return;
    }
    if (uCityLayers.x == 0) return;
    vec3 c = texelFetch(uFaces, uv + ivec2(2, 0), 0).xyz;
    vec3 h = cross(dir, c);
    float det = dot(b.xyz, h);
    if (abs(det) < 1e-6) return;
    float u = dot(d, h) / det;
    vec3 q = cross(d, b.xyz);
    float v = dot(dir, q) / det;
    float s = dot(c, q) / det;
    if (s > .06 && s < t && min(u,v) >= -1e-5 && max(u,u+v) <= 1.00001) {
        t = s; bary = vec2(u, v); hit = id;
    }
}

// 区画を近い順にたどる。高さが範囲外なら三角形は読まない。
int cityHit(vec3 origin, vec3 dir, inout float t, out vec2 bary) {
    bary = vec2(0.);
    int hit = -1;
    ivec2 dims = textureSize(uCells, 0);
    vec2 grid = (origin.xz - uCityGrid.xy) / uCityGrid.z;
    ivec2 cell = ivec2(floor(grid));
    ivec2 inc = ivec2(mix(vec2(-1.), vec2(1.), step(0., dir.xz)));
    vec2 stride = uCityGrid.z / max(abs(dir.xz), vec2(.00001));
    vec2 edge = stride * mix(fract(grid), 1. - fract(grid), step(0., dir.xz));
    float from = .0;
    int limit = uShade == 4 ? 90 : 54;
    for (int i = 0; i < limit; ++i) {
        if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, dims))) break;
        vec4 range = texelFetch(uCells, cell, 0);
        float to = min(t, min(edge.x, edge.y));
        vec2 heights = origin.y + dir.y * vec2(from, to);
        float y0 = min(heights.x, heights.y), y1 = max(heights.x, heights.y);
        if (range.y > .5 && y1 >= range.z && y0 <= range.w) {
            int cursor = int(range.x), count = int(range.y);
            // 4 面分を 1 画素からまとめて読む。8 面を超える区画では 2 画素ごとに見出しが入る。
            for (int j = 0; j < count; j += 4) {
                if (count > 8 && (j & 4) == 0) {
                    vec2 levels = cityRef(cursor++).xy;
                    if (y1 < levels.x || y0 > levels.y) { j += 4; cursor += 2; continue; }
                }
                ivec4 ids = ivec4(cityRef(cursor++));
                cityTest(ids.x, origin, dir, t, bary, hit);
                if (ids.y >= 0) cityTest(ids.y, origin, dir, t, bary, hit);
                if (ids.z >= 0) cityTest(ids.z, origin, dir, t, bary, hit);
                if (ids.w >= 0) cityTest(ids.w, origin, dir, t, bary, hit);
            }
        }
        if (t <= to || (dir.y > .0 && heights.y > 240.)) break;
        from = to;
        if (edge.x < edge.y) { cell.x += inc.x; edge.x += stride.x; }
        else { cell.y += inc.y; edge.y += stride.y; }
    }
    return hit;
}

// 反射像には本体と同じ窓割りを使う。面が粗いほど、細い窓枠や窓明かりを平均する。
vec3 citySurface(int id, vec2 uv, vec3 p, vec3 dir, float footprint) {
    ivec2 pos = faceUV(id);
    vec4 a = texelFetch(uFaces, pos, 0);
    vec4 b = texelFetch(uFaces, pos + ivec2(1,0), 0);
    vec4 c = texelFetch(uFaces, pos + ivec2(2,0), 0);
    vec4 e = texelFetch(uFaces, pos + ivec2(4,0), 0);
    vec3 base = faceColor(a.w);
    vec4 lm = cityLight(p);
    vec3 n, emit = vec3(.0);
    float vis = e.z;
    if (b.w< -1.5) {
        vec3 q = carLocal(p-a.xyz,c);
        vec3 side = abs(q)/b.xyz;
        bool top = side.y>.989 || (side.x<.992 && side.z<.992 && abs(q.y-e.x)<.015);
        if (top) {
            n = vec3(.0,1.,.0);
            base = mix(base,vec3(.8,.85,.91),uCitySnow.x*.74);
        } else {
            bool flank = side.z>.993;
            n = vec3(flank ? -c.y*sign(q.z) : c.x*sign(q.x), .0,
                     flank ? c.x*sign(q.z) : c.y*sign(q.x));
            if (q.y > e.x+.012 && (e.y<.4 || e.y>.46 || q.x>b.x-1.9)) {
                base = mix(vec3(.076,.12,.17),vec3(.24,.38,.53),side.y);
            } else if (flank) {
                float r = length(vec2(abs(q.x)-b.x+e.w,q.y-e.y))/e.y;
                if (r < 1.09) base = vec3(r<.57 ? .39 : .073);
            } else {
                bool front = q.x>.0;
                vec2 lamp = vec2(abs(q.z)-b.z+.248,q.y-(front ? .636 : .706)-max(.0,e.y-.31));
                float lens = 1.-smoothstep(.8,1.15+min(.7,footprint),length(lamp/vec2(.215,.106)));
                emit = (front ? vec3(3.7,3.5,2.94) : vec3(2.2,.039,.016))*lens;
                base = mix(base,front ? vec3(.87,.88,.80) : vec3(.75,.01,.02),lens);
            }
        }
    } else if (b.w < .0) {
        vec3 exterior = (p - a.xyz) * b.xyz;
        n = normalize(exterior + vec3(0.,.26*uv.y+.001,0.) - .11*dir);
        if (uv.x < 1.5) {
            if (uv.x < .0) {
                vec3 axis = texelFetch(uFaces,pos+ivec2(3,0),0).xyz-c.xyz;
                vec3 q = p-a.xyz-c.xyz;
                n = normalize(q-axis*dot(q,axis)/max(.00001,dot(axis,axis)));
            }
            base = mix(vec3(.21,.146,.11),vec3(.42,.39,.36),smoothstep(.37,.69,e.w));
            base = mix(base,vec3(.78,.84,.92),uCitySnow.x*uCitySnow.y*smoothstep(.25,.97,n.y));
        } else {
            float light = clamp(.51+.41*n.y,.10,.96);
            if (uv.y < .5) base = seasonTint(base,light-.42);
            base *= (.49+.063*uv.x)*mix(vec3(.58,.66,.75),vec3(1.14,1.10,1.),light);
            base = mix(base,vec3(.73,.79,.865),uCitySnow.x*uCitySnow.y*smoothstep(.18,.76,n.y));
        }
    } else {
        n = normalize(cross(b.xyz, c.xyz));
        if (dot(n, dir) > .0) n = -n;
        if (abs(n.y) < .45 && c.w >= .0 && uCityLayers.z != 0) {
            int fid = int(b.w), index = int(c.w) * 3;
            vec4 info = texelFetch(uCityFac, ivec2(fid % 1024, uCityRow+fid / 1024), 0);
            vec4 style = cityStyle(index + 2);
            vec2 cs = vec2(3.15, 3.65);
            vec4 rc = vec4(.12, .88, .22, .83);
            vec2 wc = vec2(dot(p.xz, normalize(vec2(-n.z, n.x))), p.y - info.z) / cs;
            if (index != 0 && style.x > .0) {
                vec4 d = texelFetch(uFaces, pos + ivec2(3,0), 0);
                cs = style.xy;
                rc = cityStyle(index);
                wc = d.xy + d.zw * uv.x + e.xy * uv.y;
                if (wc.y < 1. && (int(style.z) & 1) == 0) rc = vec4(.05,.95,.10,.84);
            }
            vec2 gap = min(fract(wc) - rc.xz, rc.yw - fract(wc)) * cs;
            float pane = smoothstep(.02 - footprint, .02 + footprint, min(gap.x, gap.y));
            vec2 extent = rc.yw - rc.xz;
            pane = mix(pane, extent.x * extent.y, smoothstep(.4, 1.8, footprint));
            float seed = fract(b.w * .6180339);
            vec2 side = floor(n.xz * 2. + .637);
            float face = dot(side, vec2(7., 13.));
            vec2 room = vec2(floor(wc.x / (info.x == 1. ? 3. : 1.)), floor(wc.y));
            float r = wHash(room + vec2(face * 17., seed * 61.));
            base = mix(base, vec3(.13,.22,.32) * (.7 + .6 * r), pane);
            if (uNight > .0) {
                float on = step(info.x == 5. ? .9 : .48, r);
                emit = mix(vec3(1., .68, .34), vec3(.81, .90, 1.), fract(r * 57.31))
                       * pane * mix(.04, .89, on) * (1. - .42 * smoothstep(.5, 2., footprint));
            }
        }
        if (n.y > .55) base = mix(base, vec3(.91, .94, .98), uCitySnow.x * uCitySnow.z);
    }
    float sun = max(dot(n, uSunDir), .0) * mix(cityShadow(p, n), .48, uOvercast);
    vec3 direct = base * (uCityAmb * (.62 + .45 * vis) + uSunCol * (.83 * sun));
    vec3 local = lm.rgb * exp(-max(.0, p.y - lm.a) * .105);
    vec3 night = base * (vec3(.12,.15,.22) + local * 1.3) + emit;
    return mix(direct, night, uNight);
}

vec3 cityReflection(vec3 p, vec3 dir, float dist, float rough, float px, out float hitT) {
    float farT = uShade == 4 ? 475. : 285.;
    hitT = farT;
    vec3 sky = skyAt(dir);
    vec3 ambient = mix(sky, (uHorizon * .30 + uCityAmb * .17), smoothstep(.0,.35,-dir.y));
    float detail = 1. - smoothstep(400., 900., dist);
    if (uCityGrid.z <= .0 || detail <= .0) return ambient;
    float floorT = farT;
    if (dir.y < -.005 && uCityLayers.w != 0) {
        float h = cityLight(p).a;
        floorT = clamp((h - p.y) / dir.y, .0, farT);
        if (floorT < farT) {
            float h2 = cityLight(p + dir * floorT).a;
            floorT = clamp((h2 - p.y) / dir.y, .0, farT);
        }
        hitT = floorT;
    }
    vec2 bary;
    int hit = cityHit(p, dir, hitT, bary);
    vec3 hp = p + dir * hitT;
    if (uCityRange.w > .0) detail *= 1. - smoothstep(uCityRange.w * .78, uCityRange.w, length(hp - uCityRange.xyz));
    vec3 col = ambient;
    if (hit >= 0) {
        float footprint = .025 + px * (dist + hitT) * .78 + rough * rough * hitT * .12;
        col = citySurface(hit, bary, hp, dir, footprint);
    } else if (floorT < farT) {
        vec3 m = mix(vec3(.38,.37,.35), vec3(.88,.93,.99), uCitySnow.x);
        vec3 light = cityLight(hp).rgb;
        col = m * mix(uCityAmb + uSunCol * .45 * cityShadow(hp, vec3(0.,1.,0.)),
                      vec3(.13,.15,.23) + 1.8 * light, uNight);
    }
    return mix(ambient, col, detail * (1. - smoothstep(farT * .60, farT, hitT)));
}
"""

# 反射率を掛ける前に、同じ面の反射光だけを集める。下地の白線や石材の模様をぼかさない。
GLOSS = """#version 330 core
uniform sampler2D uLight, uNormals, uDepth;
uniform mat3 uViewRay;
uniform vec3 uVertical;
uniform vec2 uNF;
uniform int uQuality;
in vec2 vUv;
out vec4 frag;

const vec2 samples[12] = vec2[](
    vec2(.0,.17), vec2(.42,.0), vec2(-.44,.31), vec2(.56,.46),
    vec2(-.08,.51), vec2(-.75,.56), vec2(.09,.68), vec2(.73,-.63),
    vec2(-.26,.82), vec2(.47,.91), vec2(-.93,.10), vec2(.04,1.)
);
vec3 pos(ivec2 pixel, vec2 invSize) {
    float d=texelFetch(uDepth,pixel,0).r;
    vec2 uv=(vec2(pixel)+.5)*invSize;
    return (uViewRay*vec3(2.*uv-1.,1.))*(uNF.x/(1.-d*(1.-uNF.x/uNF.y)));
}
void main() {
    ivec2 center = ivec2(gl_FragCoord.xy);
    vec4 ray = texelFetch(uLight,center,0);
    if (ray.w==.0) discard;
    if (ray.w>1.5) { frag=vec4(ray.rgb,.0); return; }
    float k = abs(ray.w);
    frag=vec4(ray.rgb*k,.0);
    if (uQuality==0 || k<.018) return;
    bool road = ray.w < .0;
    vec4 n = texelFetch(uNormals,center,0)/k;
    float rough = clamp((n.w-(road ? .0 : 1.))*1.25,.0,1.);
    if (!road && (rough<.084 || k<.048)) return;
    ivec2 size = textureSize(uLight,0);
    vec2 invSize=1./vec2(size);
    vec3 P = pos(center,invSize);
    float dst = length(P);
    float scale = clamp(float(size.y)/850.,.7,1.85);
    float radius = road ? (1.05+rough*rough*52.) : .52+rough*3.93;
    radius *= scale;
    vec2 major = vec2(0.,1.);
    float across=1.;
    if (road) {
        // 路面は視線の奥行き方向に光が長く伸びる。カメラの向きに追従する。
        vec2 axis = (uVertical.xy-(vUv*2.-1.)*uVertical.z)*vec2(size);
        if (dot(axis,axis)>.001) major=normalize(axis);
        float incidence=abs(dot(P,n.xyz))/max(.001,dst);
        across = mix(.31,1.,smoothstep(.12,.81,incidence));
        radius += (1.-across)*scale*.96;
    }
    mat2 axis = mat2(vec2(-major.y,major.x)*max(.93,radius*across), major*radius);
    float weight = road ? 1.12 : 2.45;
    vec3 sum = ray.rgb*weight;
    vec3 energy = ray.rgb*ray.rgb*weight;
    int count = road ? (uQuality>2 ? 12 : 8) : 4;
    for (int i=0; i<count; ++i) {
        vec2 offset = axis*samples[i];
        if (i==0 && abs(offset.x)+abs(offset.y)<.58) offset=vec2(.0,1.);
        if (i==1 && abs(offset.x)+abs(offset.y)<.58) offset=vec2(1.,.0);
        ivec2 stepPx = ivec2(round(offset));
        if (all(equal(stepPx,ivec2(0)))) continue;
        for (int side=-1;side<=1;side+=2) {
            ivec2 q = center+side*stepPx;
            if (any(lessThan(q,ivec2(0))) || any(greaterThanEqual(q,size))) continue;
            vec4 other = texelFetch(uLight,q,0);
            if (other.w*ray.w<=.0 || other.w>1.5) continue;
            vec3 nn=texelFetch(uNormals,q,0).xyz/abs(other.w);
            float w = smoothstep(.89,.992,dot(n.xyz,nn));
            if (w<=.0) continue;
            vec3 delta = pos(q,invSize)-P;
            float depth = abs(dot(n.xyz,delta));
            w *= 1.-smoothstep(.008+.001*dst,.048+.004*dst,depth);
            w *= 1.-.79*smoothstep(.02,.56,abs(ray.w-other.w));
            w *= exp2(-1.83*dot(samples[i],samples[i]));
            sum += other.rgb*w;
            energy += other.rgb*other.rgb*w;
            weight += w;
        }
    }
    vec3 gloss = mix(sum/weight,sqrt(energy/weight),road ? .4 : .18);
    float filterK = road ? .97 : smoothstep(.076,.18,rough)*.74;
    frag = vec4(mix(ray.rgb,gloss,filterK)*k, .0);
}
"""
