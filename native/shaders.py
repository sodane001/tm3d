"""TM3D ネイティブビューアのシェーダ（GLSL 3.30 core）"""

import sapporo_shaders
import night_lights
import precipitation
import shadow_detail
import sky_shaders
import vehicles
import water_shaders
import wavefield

mainVS = """#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNor;
layout(location=2) in vec4 aCol;
layout(location=3) in vec2 aUv;
layout(location=4) in float aFeat;
layout(location=5) in vec4 aMat;     // v1.2 SURF: 粗さ, f0, 金属, 雨水のたまりやすさ
layout(location=6) in vec4 aSky;     // v1.2 SURF: まわりの面からの照り返しの色, 空の見える割合
uniform vec2 uHasSurf;               // SURF の材質・光があるか
uniform mat4 uVP, uLightVP, uModel;
uniform float uNormalBias;
uniform vec4 uHas;       // 頂点属性の有無（法線, 色, UV, 建物 ID）。無いときは既定値を使う
uniform vec4 uColDef;    // 色が無いときの既定色
uniform vec4 uBank;      // 除雪の雪山: x = 1 で雪山のメッシュ, y = 高さの倍率, z = 表示する範囲（m）
uniform vec3 uBankC;     // 除雪の雪山: 範囲の中心
uniform int uLayer;
uniform float uTime;
uniform float uSway;     // 木の揺れの強さ（0 = 止める, 1 = そよ風）
out vec3 vPos, vNor; out vec4 vCol, vLight; out vec2 vUv; out float vFeat;
out vec4 vMat, vSky;
""" + vehicles.VERTEX + wavefield.VERTEX + """
void main() {
  if (uWavePatch) { placeWave(); return; }
  vec3 p = (uModel * vec4(aPos, 1.0)).xyz;
  if (uCarMode < 0 && nearby(aUv)) { gl_Position = vec4(2.,2.,2.,1.); return; }
  if (uBank.x > 0.5) p.y += aUv.x * uBank.y * (1.0 - smoothstep(uBank.z * 0.7, uBank.z, distance(p.xz, uBankC.xz)));   // UV.x = 山の高さ（m）
  if (uLayer == 5 && uHas.y > 0.5 && uSway > 0.0 && aCol.a < 0.999) {
    // 木: 風で揺れる。頂点色の α が揺れやすさ（根元は動かず、梢と枝先ほど大きく揺れる）
    float w = (1.0 - aCol.a) * 2.55;
    float ph = dot(p.xz, vec2(0.071, 0.053));
    float g = sin(uTime * 1.1 + ph) * 0.55 + sin(uTime * 2.3 + ph * 1.9 + 1.3) * 0.28 + sin(uTime * 0.37 + ph * 0.3) * 0.5 + 0.25;
    p.xz += vec2(0.8, 0.6) * g * w * 0.15 * uSway;
    p += vec3(sin(uTime * 5.3 + p.y * 2.9 + p.x * 3.7), sin(uTime * 4.1 + p.x * 3.1 + p.z * 2.3) * 0.6,
              sin(uTime * 4.7 + p.z * 3.3 + p.y * 2.1)) * 0.014 * w * uSway;
  }
  vec3 nor = uHas.x > 0.5 ? aNor : vec3(0.0, 1.0, 0.0);
  vPos = p; vNor = nor;
  vCol = uHas.y > 0.5 ? aCol : uColDef;
  vUv = uHas.z > 0.5 ? aUv : vec2(-1.0);
  vFeat = uHas.w > 0.5 ? aFeat : 0.0;
  vMat = uHasSurf.x > 0.5 ? aMat : vec4(0.7, 0.04, 0.0, 0.0);
  vSky = uHasSurf.y > 0.5 ? aSky : vec4(0.0, 0.0, 0.0, 1.0);
  if (uCarMode > 0) {
    p = vehiclePosition(aPos);
    nor = vehicleNormal(aNor);
    vPos = p;
    vNor = nor;
    vCol.rgb *= mix(vec3(1.),aCarTint.rgb,aUv.x);
    vSky.rgb *= aUv.y;
    vSky.a = clamp(aSky.a*(.93+.34*nor.y)*aUv.y,.0,1.);
  }
  vLight = uLightVP * vec4(p + nor * uNormalBias, 1.0);
  gl_Position = uVP * vec4(p, 1.0);
}"""

mainFS = """#version 330 core
in vec3 vPos, vNor; in vec4 vCol, vLight; in vec2 vUv; in float vFeat;
in vec4 vMat, vSky;
uniform vec2 uHasSurf;        // v1.2 SURF: x = 頂点ごとの材質あり, y = 焼き込んだ光あり
uniform int uMode;            // 0 = 頂点色メッシュ, 1 = 航空写真の地形, 2 = 写真テクスチャ付き建物, 3 = 看板, 4 = 街路
uniform int uLayer;           // レイヤー番号（1 建物, 4 水, 5 木, 9 車 …）
uniform sampler2D uTex;
uniform sampler2DShadow uShadow;
uniform bool uShadowOn, uWindows;
uniform bool uSapporo;
uniform float uTreeRange;
uniform int uPcf;             // 影の縁をぼかす範囲（0 = 1 点, 1 = 3×3, 2 = 5×5）… グラフィックの設定で変わる
uniform float uDetail;        // 地面の細部を描く距離の倍率（1 = 標準）
uniform vec3 uSunDir, uSunCol, uAmb, uHorizon, uCam;
uniform float uSel, uFog, uShadowBias;
uniform vec3 uDrawC, uZenith;  // 描画距離: 範囲の中心（歩行 = 自分, 俯瞰 = 見ている場所）と、空の色（上のほう）
uniform float uDraw, uDrawW;   // 描画距離: 半径（0 = 無制限）と、端を空へなじませる幅
uniform int uTownFade;
uniform float uOvercast;       // 天気: 0 = 晴れ, 1 = 雨や雪の曇り空（影が薄れ、空の映り込みが灰色になる）
uniform float uWet;            // 天気: 雨で濡れた度合い（0〜1）
uniform float uRain, uFall;    // 実際の降水。晴れ間の路面の濡れが残る間も、雨粒は止める
uniform float uSnow;           // 天気: 雪の積もり具合（0〜1）
uniform float uGrade;          // 天気: 全体の明るさ（曇りは少し暗い）
uniform float uSSR;            // 1 = 濡れた地面の映り込みは仕上げで足す（α に映り込みの強さを書いて渡す）
uniform int uShade;             // シェーダー（描画のリアルさ）: 0 = 簡易, 1 = 基本, 2 = 標準, 3 = リアル, 4 = 写実
uniform vec4 uSnowOpt;          // 雪: 量（0.6 少なめ・1 ふつう・1.4 多め）/ 車道（0 圧雪・1 まだら・2 除雪済み）/ 1 = 歩道も除雪 / -
uniform vec4 uSnowOpt2;         // 雪: 1 = 屋根に積もる / 1 = 木を冬の姿に / 1 = 水面が凍る / -
uniform vec4 uTint;           // a > 0 のとき頂点色の代わりに使う（ピン）
uniform float uNight;         // 0 = 昼, 1 = 夜
uniform float uStyled;        // 1 = 建物の色・細部は地図側で決めてある（箱の建物を作り直した地図）
uniform float uGroundModel;   // 1 = 地面は写真ではなく材質の色（質感はここで描く）
uniform float uGridRot;       // 街区の向き（rad）。舗装の目地をそろえる
uniform sampler2D uMatMap;    // 地面の材質の番号（R）
uniform vec4 uMatB;           // その範囲（ENU: x0, y0, x1, y1）
uniform sampler2D uFlowMap;   // 川の流れ（RG: 向き 東・北, B: 岸からの距離 1/6 m, A: 速さ）。範囲は uMatB と同じ
uniform float uHasFlow;       // 1 = 流れの画像がある
uniform vec4 uNoWin;          // 窓明かりを付けない建物 ID（最大 4）
uniform sampler2D uLightMap;  // 夜の光（RGB）と地面の高さ（A）
uniform int uFeatureRow;      // 窓割りの末尾から建物の分類、高さ、足元の高さ、材質区分の順
uniform sampler2D uFacTex;    // 窓割りの表（1 件 = 3 画素: 窓の範囲 / ガラスの色と縦の桟 / マスの大きさ・指定・枠の明るさ）
uniform float uFacade;        // 1 = このメッシュの UV は窓割りのマスの番号（柱間, 階）
uniform float uTime;
uniform vec4 uLightB;         // ライトマップの範囲（ENU: x0, y0, x1, y1）
uniform vec2 uGround;         // 地面の高さの復元（offset, scale）
layout(location=0) out vec4 outColor;
layout(location=1) out vec4 outNrm;     // 面の向き（映り込みの仕上げで使う）
""" + precipitation.SHELTER + """

float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float hash3(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float noise3(vec3 p) {
  vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1, 0, 0)), f.x), mix(hash3(i + vec3(0, 1, 0)), hash3(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash3(i + vec3(0, 0, 1)), hash3(i + vec3(1, 0, 1)), f.x), mix(hash3(i + vec3(0, 1, 1)), hash3(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
// 葉の模様: マスごとに 1 枚の葉（向きと位置がばらばらの楕円）。x = 葉の中ほど大きい（0 以下 = すき間）, y = その葉の番号
// rot = 向きのばらつき（1 = 好きな向き, 0 に近いほど縦にそろう … 針葉樹の葉）
vec2 leafCells(vec2 p, float rot) {
  vec2 i = floor(p), f = fract(p);
  float best = -1.0, id = 0.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 g = vec2(x, y);
    float h1 = hash(i + g), h2 = hash(i + g + 17.3), h3 = hash(i + g + 31.7);
    vec2 c = g + vec2(h1, h2) - f;
    float a = (h3 - 0.5) * 6.283 * rot;
    float ca = cos(a), sa = sin(a);
    vec2 d = vec2(c.x * ca + c.y * sa, -c.x * sa + c.y * ca);
    float e = 1.0 - length(d / vec2(0.30, 0.64));
    if (e > best) { best = e; id = h3; }
  }
  return vec2(best, id);
}
// 幅 e でなめらかにした「a ≦ x ≦ b」
float inband(float x, float a, float b, float e) { return clamp((x - a) / e + 0.5, 0.0, 1.0) * clamp((b - x) / e + 0.5, 0.0, 1.0); }

// ---------------------------------------------------------------- 地面の材質
// m: 1 アスファルト 2 歩道の舗装 3 縁石 4 芝 5 園路 6 小道 7 広場 8 駐車場 9 土 10 バラスト 11 コンクリート
//    12 砂利 13 林床 14 畑 15 水 16 競技場 17 敷地の舗装（0 = 周辺）
// 小石・砂利: いちばん近い石までの距離（0 = 石の中心）と、その石の番号
float pebble(vec2 t, out float id) {
  vec2 i = floor(t), f = fract(t);
  float best = 9.0; id = 0.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 g = vec2(x, y);
    vec2 o = vec2(hash(i + g), hash(i + g + 17.3));
    float d = length(g + o - f);
    if (d < best) { best = d; id = hash(i + g + 5.1); }
  }
  return best;
}
// c: 材質の基本の色, p: 位置（m）, q: 模様の座標（道や街区の向きに合わせた m）
// gb: xy = 表面の細かな凹凸の傾き（東西, 南北）, z = つや（0〜1）
vec3 groundMat(int m, vec3 c, vec2 p, vec2 q, float dist, out vec3 gb) {
  float nearF = clamp(1.0 - dist / 60.0, 0.0, 1.0);
  float midF = clamp(1.0 - dist / 500.0, 0.0, 1.0);
  float farF = clamp(1.0 - dist / 2500.0, 0.0, 1.0);
  float px = max(fwidth(p.x), fwidth(p.y));                       // 1 画素の大きさ（m）
  float n2 = clamp(1.0 - dist / 16.0, 0.0, 1.0);                  // 足元だけの細部
  float g1 = vnoise(p * 0.045), g2 = vnoise(p * 0.31 + 5.0);
  float fine = nearF > 0.0 ? (vnoise(p * 19.0) + vnoise(p * 57.0)) * 0.5 - 0.5 : 0.0;
  float mid = midF > 0.0 ? vnoise(p * 2.6) - 0.5 : 0.0;
  gb = vec3(0.0, 0.0, 0.1);
  float bf = 0.0, ba = 0.0;                                        // 凹凸の細かさ（1/m）と強さ
  if (m == 0 && uGroundModel < 1.5) {
    // 地図の外側: 街区の中は、屋根が並んで見えるように描く（建物の形を作っていない地図だけ）
    float lot = 1.0 - smoothstep(0.03, 0.09, distance(c, vec3(0.439, 0.439, 0.431)));
    if (lot > 0.0) {
      vec2 t = q / vec2(13.0, 9.0);
      vec2 id = floor(t), f = fract(t), w = max(fwidth(t), vec2(1e-4));
      float r1 = hash(id), r2 = hash(id + 7.3), r3 = hash(id + 19.1);
      vec2 lo = vec2(0.08 + 0.2 * r1, 0.10 + 0.2 * r2), hi = vec2(0.92 - 0.2 * r2, 0.90 - 0.2 * r3);
      float inR = inband(f.x, lo.x, hi.x, w.x) * inband(f.y, lo.y, hi.y, w.y) * step(0.14, r2);
      float shd = inband(f.x, lo.x + 0.05, hi.x + 0.12, w.x) * inband(f.y, lo.y - 0.12, hi.y - 0.05, w.y) * step(0.14, r2);
      vec3 roof = r3 < 0.30 ? vec3(0.62, 0.62, 0.60) : r3 < 0.50 ? vec3(0.45, 0.46, 0.48) : r3 < 0.65 ? vec3(0.30, 0.34, 0.44) :
                  r3 < 0.80 ? vec3(0.50, 0.38, 0.32) : vec3(0.72, 0.71, 0.68);
      c = mix(c, mix(c * (1.0 - 0.3 * shd), roof * (0.85 + 0.3 * r1), inR), lot);
    }
  }
  c *= 0.90 + 0.20 * mix(0.5, g1, farF);
  if (m == 1 || m == 8 || m == 17) {
    // アスファルト: 色むら・わだちの筋・補修の継ぎはぎ・ひび・油じみ・骨材の粒・マンホール
    c *= 1.0 + (g2 - 0.5) * 0.12 * midF;
    c *= 1.0 + (vnoise(q * vec2(0.06, 1.7) + 3.0) - 0.5) * 0.16 * midF;      // 車の通る向きにのびる濃淡
    vec2 pt = q / vec2(9.0, 3.2);
    vec2 pc = floor(pt);
    if (hash(pc + 2.7) > 0.84) {
      vec2 pf = (0.5 - abs(fract(pt) - 0.5)) * vec2(9.0, 3.2);              // 継ぎはぎの縁までの距離（m）
      c *= 1.0 - (0.08 + 0.08 * hash(pc)) * midF;
      c *= 1.0 - 0.30 * (1.0 - smoothstep(0.015, 0.035 + px, min(pf.x, pf.y))) * nearF;   // 縁のシール材
    }
    float cr = abs(vnoise(p * 0.8 + 11.0) - 0.5);                      // ひび: 途切れ途切れに
    float crack = (1.0 - smoothstep(0.0, 0.006 + px * 0.4, cr)) * step(0.64, g2) * step(0.5, vnoise(p * 2.3 + 3.0));
    c *= 1.0 - 0.22 * crack * nearF;
    c *= 1.0 - 0.10 * smoothstep(0.70, 0.90, vnoise(p * 0.55 + 40.0)) * midF;            // 油じみ
    c *= 1.0 + mid * 0.08 + fine * 0.22 * nearF;
    if (n2 > 0.0) {                                                     // 骨材: 砕石の粒と、ところどころの白い石
      float a1 = clamp(1.0 - px * 150.0, 0.0, 1.0), a2 = clamp(1.0 - px * 80.0, 0.0, 1.0);
      c *= 1.0 + (vnoise(p * 170.0) + vnoise(p * 410.0 + 7.0) - 1.0) * 0.30 * n2 * a1;
      vec2 st = p * 80.0, si = floor(st);
      float sr = hash(si + 3.1);
      if (sr > 0.90) {                                                  // 白っぽい砕石: 丸い粒
        float sd = length(fract(st) - 0.5 - (vec2(hash(si + 8.0), hash(si + 21.0)) - 0.5) * 0.4);
        c += vec3(0.11, 0.105, 0.10) * (sr - 0.90) * 10.0 * (1.0 - smoothstep(0.16, 0.34, sd)) * n2 * a2;
      }
    }
    if (m == 17) c *= 1.0 + (vnoise(p * 0.9) - 0.5) * 0.16 * midF;
    if (m == 1 && nearF > 0.0) {                                        // マンホール（道の中ほどに、ところどころ）
      vec2 mt = q / vec2(37.0, 6.4) + vec2(0.0, 0.5);
      vec2 mi = floor(mt);
      if (hash(mi + 9.0) > 0.55) {
        vec2 mc = (mi + vec2(0.2 + 0.6 * hash(mi + 1.3), 0.32 + 0.36 * hash(mi + 4.1)) - vec2(0.0, 0.5)) * vec2(37.0, 6.4);
        float r = length(q - mc);
        if (r < 0.46) {
          float iron = 1.0 - smoothstep(0.30, 0.31 + px, r);
          float rim = (1.0 - smoothstep(0.40, 0.41 + px, r)) * (1.0 - iron);
          vec2 d = (q - mc) * 16.0;                                     // 鋳鉄のふたの滑り止め模様
          float pat = step(0.5, fract(r * 9.0)) * 0.5 + step(0.55, abs(sin(d.x) * sin(d.y))) * 0.5;
          pat = mix(0.5, pat, clamp(1.0 - px * 30.0, 0.0, 1.0));
          vec3 lid = vec3(0.21, 0.20, 0.19) * (0.75 + 0.5 * pat) * (0.9 + 0.2 * hash(mi));
          c = mix(c, mix(c * 1.25 + 0.05, lid, iron), (iron + rim) * nearF);
          gb.z = mix(gb.z, 0.6, iron);
        }
      }
    }
    gb.z = max(gb.z, 0.32);
    bf = 42.0; ba = 0.55;
  } else if (m == 2 || m == 7 || m == 6) {
    // 舗装ブロック・平板: 目地と 1 枚ごとの色の差、目地のへこみ、汚れ、目地の苔
    float sz = m == 2 ? 0.30 : m == 7 ? 0.60 : 1.2;
    vec2 t = q / sz;
    if (m == 2) t.x += 0.5 * floor(t.y);
    vec2 ft = fract(t) - 0.5;
    vec2 f = abs(ft) * 2.0;
    vec2 w = fwidth(q / sz) * 2.0;
    float vis = 1.0 - smoothstep(0.25, 0.9, max(w.x, w.y));
    float jx = 1.0 - smoothstep(0.0, 0.07 + w.x, 1.0 - f.x), jy = 1.0 - smoothstep(0.0, 0.07 + w.y, 1.0 - f.y);
    float joint = max(jx, jy);
    float bid = hash(floor(t));
    c *= 1.0 + (bid - 0.5) * 0.16 * vis;
    c = mix(c, c * 1.07 + 0.01, step(0.985, hash(floor(t) + 7.7)) * vis);           // 取り替えた新しいブロック
    c *= 1.0 - 0.28 * joint * vis;
    c = mix(c, c * vec3(0.74, 0.92, 0.58), joint * vis * 0.7 * smoothstep(0.55, 0.85, vnoise(p * 0.23 + 70.0)));
    c *= 1.0 - 0.14 * smoothstep(0.55, 0.9, vnoise(p * 0.4 + 3.0)) * midF;            // 黒ずみ
    c *= 0.95 + 0.10 * g2 + fine * 0.12 * nearF;
    if (n2 > 0.0) c *= 1.0 + (vnoise(p * 190.0) - 0.5) * 0.18 * n2 * clamp(1.0 - px * 160.0, 0.0, 1.0);
    // 目地に向かって面が下がる（面取り）: 日の向きで片側が明るく、反対側が暗くなる
    gb.xy = vec2(sign(ft.x) * jx, sign(ft.y) * jy) * 0.55 * vis;
    gb.z = 0.18;
    bf = 30.0; ba = 0.25;
  } else if (m == 4 || m == 13) {
    // 芝・草地・林床: 濃淡、枯れ色のむら、踏まれて土が出たところ、葉の筋、小さな花・落ち葉
    c *= mix(1.0, 0.80 + 0.40 * g2, midF);
    c = mix(c, c * vec3(1.18, 1.08, 0.72), smoothstep(0.58, 0.85, vnoise(p * 0.11 + 9.0)) * 0.45);
    if (m == 4) {
      c *= 1.0 + 0.035 * sin(q.y * 6.2832 / 1.9) * midF;                               // 芝刈りの筋
      c = mix(c, vec3(0.40, 0.34, 0.25), smoothstep(0.80, 0.93, vnoise(p * 0.17 + 21.0)) * 0.5 * midF);
    }
    c *= 1.0 + mid * 0.30 + fine * 0.4 * nearF;
    if (n2 > 0.0) {
      float a1 = clamp(1.0 - px * 60.0, 0.0, 1.0);
      float bl = vnoise(p * vec2(96.0, 19.0) + 1.7) * 0.4 + vnoise(vec2(p.x + p.y, p.y - p.x) * vec2(84.0, 16.0)) * 0.4
               + vnoise(vec2(p.x - 0.5 * p.y, p.y + 0.5 * p.x) * vec2(17.0, 110.0)) * 0.2;
      c *= 1.0 + (bl - 0.5) * 1.0 * n2 * a1;                                          // 葉の 1 枚ずつの明暗
      if (m == 4) {
        // 白詰草・たんぽぽ: 小さな丸い花が、ところどころにかたまって咲く
        vec2 ft_ = p / 0.06, fi = floor(ft_);
        float fl = hash(fi + 31.7);
        float patch_ = smoothstep(0.62, 0.8, vnoise(p * 0.35 + 50.0));
        if (fl > 0.97 - 0.05 * patch_ && patch_ > 0.0) {
          float fd = length(fract(ft_) - 0.5 - (vec2(hash(fi + 2.0), hash(fi + 6.0)) - 0.5) * 0.5);
          vec3 fcol = hash(fi + 11.0) > 0.8 ? vec3(0.95, 0.84, 0.22) : vec3(0.93, 0.94, 0.90);
          c = mix(c, fcol, (1.0 - smoothstep(0.16, 0.26, fd)) * n2 * a1 * patch_ * 0.9);
        }
      } else {
        // 落ち葉: 向きのばらばらな楕円の葉
        vec2 lt = p / 0.11, li = floor(lt);
        float lr = hash(li + 12.0);
        if (lr > 0.84) {
          vec2 lc = fract(lt) - 0.5 - (vec2(hash(li + 3.0), hash(li + 9.0)) - 0.5) * 0.45;
          float ang = hash(li + 5.0) * 6.2832;
          vec2 lo = vec2(cos(ang) * lc.x + sin(ang) * lc.y, -sin(ang) * lc.x + cos(ang) * lc.y);
          float ld = length(lo * vec2(1.0, 2.2));
          vec3 lcol = mix(vec3(0.40, 0.27, 0.13), vec3(0.62, 0.47, 0.18), hash(li + 1.0));
          lcol *= 0.85 + 0.3 * smoothstep(0.0, 0.03, abs(lo.y));                       // 葉脈
          c = mix(c, lcol, (1.0 - smoothstep(0.21, 0.25, ld)) * n2 * a1 * 0.85);
        }
      }
    }
    if (m == 13) c *= 0.9;
    bf = 26.0; ba = 0.9;
  } else if (m == 5 || m == 9 || m == 12 || m == 10 || m == 14) {
    // 砂利・土・バラスト・畑
    c *= 0.92 + 0.16 * g2;
    if (m == 14) {
      float crop = step(0.45, hash(floor(q / vec2(70.0, 28.0))));
      c = mix(c, c * vec3(0.72, 1.02, 0.62), crop * 0.7);
      c *= 1.0 + 0.07 * sin(q.x * 6.2832 / 1.2) * midF;
      gb.x = 0.5 * cos(q.x * 6.2832 / 1.2) * nearF;                                     // うねの凹凸
    }
    c *= 1.0 + mid * 0.16 + fine * (m == 10 ? 0.5 : 0.30) * nearF;
    if (n2 > 0.0 && (m == 10 || m == 12 || m == 5)) {
      // 石の 1 個ずつ: 明るさの違いと、石と石のすき間の影
      float sz = m == 10 ? 0.055 : 0.028;
      float a1 = clamp(1.0 - px / sz * 1.6, 0.0, 1.0);
      float id;
      float d = pebble(p / sz, id);
      c *= 1.0 + ((id - 0.5) * 0.5 - smoothstep(0.35, 0.7, d) * 0.45) * n2 * a1;
      if (m == 10) c = mix(c, c * vec3(1.12, 0.92, 0.78), step(0.8, id) * n2 * a1 * 0.6);        // さびた色の石
    } else if (n2 > 0.0 && m == 9) {
      c *= 1.0 + (vnoise(p * 130.0) + vnoise(p * 310.0) - 1.0) * 0.22 * n2 * clamp(1.0 - px * 120.0, 0.0, 1.0);
      c *= 1.0 - 0.18 * (1.0 - smoothstep(0.0, 0.01, abs(vnoise(p * 1.7 + 8.0) - 0.5))) * n2;   // 乾いた土のひび
    }
    bf = m == 10 ? 18.0 : 30.0; ba = m == 10 ? 1.1 : 0.7;
  } else if (m == 15 || m == 16) {
    c *= 1.0 + fine * 0.05 * nearF;
    gb.z = m == 16 ? 0.25 : 0.1;
  } else {
    // コンクリート（敷地・建物の足元・縁石）: 目地・雨だれの汚れ・細いひび
    if (m == 11) {
      vec2 t = q / 3.0;
      vec2 f = abs(fract(t) - 0.5) * 2.0;
      vec2 w = fwidth(t) * 2.0;
      float vis = 1.0 - smoothstep(0.25, 0.9, max(w.x, w.y));
      c *= 1.0 - 0.22 * vis * max(1.0 - smoothstep(0.0, 0.012 + w.x, 1.0 - f.x), 1.0 - smoothstep(0.0, 0.012 + w.y, 1.0 - f.y));
      c *= 1.0 + (hash(floor(t)) - 0.5) * 0.07 * vis;
    }
    if (m == 3) {
      // 縁石・側溝: 0.6 m ごとの継ぎ目（UV = 線に沿った距離）
      float t = q.x / 0.6;
      float w = fwidth(t) * 2.0;
      float vis = 1.0 - smoothstep(0.25, 0.9, w);
      c *= 1.0 - 0.30 * vis * (1.0 - smoothstep(0.0, 0.03 + w, 1.0 - abs(fract(t) - 0.5) * 2.0));
      c *= 1.0 + (hash(vec2(floor(t), 3.0)) - 0.5) * 0.08 * vis;
    }
    c *= 1.0 - 0.12 * smoothstep(0.5, 0.85, vnoise(p * vec2(0.9, 0.25) + 14.0)) * midF;         // 流れた汚れ
    float cr = abs(vnoise(p * 1.3 + 27.0) - 0.5);
    c *= 1.0 - 0.14 * (1.0 - smoothstep(0.0, 0.004 + px * 0.4, cr)) * step(0.74, vnoise(p * 0.7 + 2.0)) * nearF * float(m != 3);
    c *= 0.94 + 0.12 * g2 + mid * 0.08 + fine * 0.14 * nearF;
    if (n2 > 0.0) c *= 1.0 + (vnoise(p * 210.0) - 0.5) * 0.16 * n2 * clamp(1.0 - px * 170.0, 0.0, 1.0);
    gb.z = 0.2;
    bf = 34.0; ba = 0.3;
  }
  if (bf > 0.0 && nearF > 0.0) {
    // 表面の細かな凹凸（骨材・葉・石）の傾き: 日の当たる側と陰の側ができる
    float e = 0.35 / bf;
    float h0 = vnoise(p * bf) + 0.5 * vnoise(p * bf * 2.7 + 9.0);
    float hx = vnoise((p + vec2(e, 0.0)) * bf) + 0.5 * vnoise((p + vec2(e, 0.0)) * bf * 2.7 + 9.0);
    float hz = vnoise((p + vec2(0.0, e)) * bf) + 0.5 * vnoise((p + vec2(0.0, e)) * bf * 2.7 + 9.0);
    gb.xy += vec2(hx - h0, hz - h0) * ba * nearF * clamp(1.0 - px * bf * 0.8, 0.0, 1.0);
  }
  return c;
}
// 地面の細かな凹凸とつやを、明るさに反映する（col = 照らされた色）
vec3 groundRelief(vec3 col, vec3 gb, vec3 v, float lit) {
  vec3 nb = normalize(vec3(-gb.x, 1.0, -gb.y));
  float rel = dot(nb, uSunDir) - uSunDir.y;                          // 平らな面とくらべた日の当たり方
  col *= 1.0 + clamp(rel * 1.5, -0.4, 0.4) * lit + (nb.y - 1.0) * 0.5 * (1.0 - lit);   // 日陰では、くぼみが少し暗い
  float day = 1.0 - uNight;
  float graze = pow(1.0 - clamp(v.y, 0.0, 1.0), 5.0);                // 浅い角度で見た面は、空を映して白っぽい
  col = mix(col, uHorizon * 0.85, graze * gb.z * 0.55 * day);
  vec3 hv = normalize(uSunDir + v);
  col += uSunCol * pow(max(dot(nb, hv), 0.0), 48.0) * gb.z * 0.5 * lit;   // 日の照り返し
  return col;
}

// 地面の材質の番号。4 近傍のうち、補間の重みの合計がいちばん大きい材質を選ぶ → 境目が階段状にならず、なめらかな線になる。
// edge = 境目からの離れ具合（0 = 境目の上、1 = 1 画素以上内側）
int matAt(vec2 muv, out float edge) {
  vec2 ts = vec2(textureSize(uMatMap, 0));
  vec2 f = muv * ts - 0.5;
  ivec2 i = ivec2(floor(f));
  f -= vec2(i);
  ivec2 hi = ivec2(ts) - 1;
  int a = int(texelFetch(uMatMap, clamp(i, ivec2(0), hi), 0).r * 255.0 + 0.5);
  int b = int(texelFetch(uMatMap, clamp(i + ivec2(1, 0), ivec2(0), hi), 0).r * 255.0 + 0.5);
  int c = int(texelFetch(uMatMap, clamp(i + ivec2(0, 1), ivec2(0), hi), 0).r * 255.0 + 0.5);
  int d = int(texelFetch(uMatMap, clamp(i + ivec2(1, 1), ivec2(0), hi), 0).r * 255.0 + 0.5);
  float wa = (1.0 - f.x) * (1.0 - f.y), wb = f.x * (1.0 - f.y), wc = (1.0 - f.x) * f.y, wd = f.x * f.y;
  float sa = wa + (b == a ? wb : 0.0) + (c == a ? wc : 0.0) + (d == a ? wd : 0.0);
  float sb = wb + (a == b ? wa : 0.0) + (c == b ? wc : 0.0) + (d == b ? wd : 0.0);
  float sc = wc + (a == c ? wa : 0.0) + (b == c ? wb : 0.0) + (d == c ? wd : 0.0);
  float sd = wd + (a == d ? wa : 0.0) + (b == d ? wb : 0.0) + (c == d ? wc : 0.0);
  int m = a; float best = sa;
  if (sb > best) { m = b; best = sb; }
  if (sc > best) { m = c; best = sc; }
  if (sd > best) { m = d; best = sd; }
  edge = clamp(best * 2.0 - 1.0, 0.0, 1.0);
  return m;
}

// ---------------------------------------------------------------- 窓の割り付け
// 壁の位置（水平方向・建物の足元からの高さ）と建物の種類だけで決まるので、昼も夜も同じ場所に窓がある。
// cls: 0 その他 1 オフィス 2 商業 3 ホテル 4 住宅 5 公共・学校 6 医療 7 飲食・娯楽 8 駐車場・倉庫 9 駅
struct Win {
  vec2 cell;     // マスの番号（横, 階）
  vec2 f;        // マスの中の位置 0..1
  vec2 cs;       // マスの大きさ（m）
  vec4 rc;       // 窓の範囲（x0, x1, y0, y1）
  vec2 fw;       // 1 画素あたりのマス数（遠くの窓をならすため）
  vec2 tg;       // 壁に沿う水平方向
  float along;   // 壁に沿った位置（m）
  float side;    // 壁面の向きの番号
  float mask;    // 窓ガラスと枠 = 1
  float frame;   // 枠・桟 = 1
  float gnd;     // 1 階 = 1
};

// 窓の範囲 w.rc から、窓（mask）と枠・桟（frame）を求める。mul / mulY = 縦・横の桟で分ける数
void winFinish(inout Win w, float mul, float mulY) {
  vec4 rc = w.rc; vec2 cs = w.cs;
  vec2 e = max(w.fw, vec2(1e-4));
  w.mask = inband(w.f.x, rc.x, rc.y, e.x) * inband(w.f.y, rc.z, rc.w, e.y);
  // 枠と桟（5 cm）。遠くでは消す
  vec2 u = (w.f - rc.xz) / (rc.yw - rc.xz);
  float ex = 0.05 / (cs.x * (rc.y - rc.x)), ey = 0.05 / (cs.y * (rc.w - rc.z));
  float lx = mul > 0.5 ? abs(fract(u.x * mul + 0.5) - 0.5) / mul : 1.0;
  float ly = mulY > 0.5 ? abs(fract(u.y * mulY + 0.5) - 0.5) / mulY : 1.0;
  float fr = 1.0 - smoothstep(ex * 0.5, ex * 0.5 + e.x / (rc.y - rc.x), min(lx, min(u.x, 1.0 - u.x)));
  fr = max(fr, 1.0 - smoothstep(ey * 0.5, ey * 0.5 + e.y / (rc.w - rc.z), min(ly, min(u.y, 1.0 - u.y))));
  w.frame = fr * (1.0 - smoothstep(0.03, 0.12, max(e.x, e.y)));
}

Win winLayout(vec3 p, vec3 n, float h, int cls, float fh) {
  Win w;
  w.tg = normalize(vec2(-n.z, n.x) + 1e-5);
  w.along = dot(p.xz, w.tg);
  vec2 qd = floor(n.xz * 2.0 + 0.637);
  w.side = qd.x * 7.0 + qd.y * 13.0;
  vec2 cs = vec2(2.7, 3.3); vec4 rc = vec4(0.16, 0.84, 0.30, 0.84); float mul = 2.0;
  if (cls == 1 || cls == 6) { cs = vec2(3.2, 3.9); rc = vec4(0.03, 0.97, 0.26, 0.86); mul = 2.0; }        // 横長の連続窓
  else if (cls == 3) { cs = vec2(3.7, 3.1); rc = vec4(0.30, 0.70, 0.24, 0.84); mul = 1.0; }               // 客室の縦長窓
  else if (cls == 4) { cs = vec2(3.3, 2.9); rc = vec4(0.10, 0.66, 0.07, 0.80); mul = 2.0; }               // 掃き出し窓
  else if (cls == 2 || cls == 7 || cls == 9) { cs = vec2(3.4, 4.1); rc = vec4(0.05, 0.95, 0.22, 0.86); mul = 3.0; }
  else if (cls == 5) { cs = vec2(3.0, 3.7); rc = vec4(0.10, 0.90, 0.30, 0.84); mul = 3.0; }
  else if (cls == 8) { cs = vec2(5.0, 3.0); rc = vec4(0.0, 1.0, 0.45, 0.92); mul = 0.0; }                 // 駐車場の開口
  else if (cls == 10) { cs = vec2(3.5, 2.75); rc = vec4(0.24, 0.76, 0.30, 0.78); mul = 2.0; }             // 戸建ての腰窓
  cs.x *= 0.88 + 0.26 * fract(fh * 7.13);
  vec2 c = vec2(w.along / cs.x, h / cs.y);
  w.cell = floor(c); w.f = fract(c); w.cs = cs; w.fw = fwidth(c);
  w.gnd = w.cell.y < 0.5 ? 1.0 : 0.0;
  if (w.gnd > 0.5 && cls != 8 && cls != 10) {              // 1 階: 店先・玄関の大きなガラス
    rc = (cls == 4) ? vec4(0.2, 0.8, 0.12, 0.74) : vec4(0.05, 0.95, 0.12, 0.80);
    mul = (cls == 4) ? 2.0 : 3.0;
  }
  w.rc = rc;
  winFinish(w, mul, 0.0);
  if (cls == 10) w.mask *= step(0.3, hash(w.cell + vec2(w.side * 3.0, fh * 17.0)));   // 窓のない壁もある
  return w;
}

// 建物ごとに決めた窓割り（外壁の写真から読み取ったもの・作り込んだランドマーク）。
// uv = (柱間の番号, 階)。t0 = 窓の範囲、t1 = ガラスの色と縦の桟の数、t2 = マスの大きさ (m)・指定・枠の明るさ
Win winFacade(vec3 p, vec3 n, vec2 uv, vec4 t0, vec4 t1, vec4 t2) {
  Win w;
  w.tg = normalize(vec2(-n.z, n.x) + 1e-5);
  w.along = dot(p.xz, w.tg);
  vec2 qd = floor(n.xz * 2.0 + 0.637);
  w.side = qd.x * 7.0 + qd.y * 13.0;
  int flags = int(t2.z + 0.5);
  float mul = t1.a;
  w.cell = floor(uv); w.f = fract(uv); w.cs = t2.xy; w.fw = fwidth(uv);
  w.gnd = (w.cell.y < 0.5 && (flags & 1) == 0) ? 1.0 : 0.0;
  w.rc = t0;
  if (w.gnd > 0.5) { w.rc = vec4(0.05, 0.95, 0.10, 0.84); mul = max(2.0, floor(w.cs.x / 1.3)); }   // 1 階: 店先・玄関の大きなガラス
  winFinish(w, mul, (flags & 2) != 0 ? 2.0 : 0.0);
  return w;
}

// 明かりの色（色温度）。t = 0..1 の乱数
const vec3 C_WARM = vec3(1.0, 0.74, 0.46), C_WWHITE = vec3(1.0, 0.83, 0.62), C_NEUT = vec3(1.0, 0.92, 0.79),
           C_DAY = vec3(0.95, 0.97, 1.0), C_COOL = vec3(0.82, 0.9, 1.0), C_FLUO = vec3(0.88, 1.0, 0.9);
vec3 lampColor(int cls, float t) {
  if (cls == 1) return t < 0.15 ? C_NEUT : t < 0.7 ? C_DAY : t < 0.9 ? C_COOL : C_FLUO;
  if (cls == 2) return t < 0.3 ? C_WWHITE : t < 0.75 ? C_NEUT : C_DAY;
  if (cls == 3) return t < 0.6 ? C_WARM : t < 0.95 ? C_WWHITE : C_NEUT;
  if (cls == 4) return t < 0.3 ? C_WARM : t < 0.55 ? C_WWHITE : t < 0.8 ? C_NEUT : C_DAY;
  if (cls == 5) return t < 0.6 ? C_DAY : t < 0.9 ? C_COOL : C_NEUT;
  if (cls == 6) return t < 0.2 ? C_NEUT : t < 0.7 ? C_DAY : C_COOL;
  if (cls == 7) return t < 0.45 ? C_WARM : t < 0.8 ? C_WWHITE : C_NEUT;
  if (cls == 8) return t < 0.5 ? C_FLUO : C_COOL;
  if (cls == 9) return t < 0.6 ? C_DAY : C_NEUT;
  return t < 0.25 ? C_WARM : t < 0.55 ? C_WWHITE : t < 0.8 ? C_NEUT : C_DAY;
}

// 窓の奥の部屋（天井の照明・床・奥の壁）を視線から求める。部屋の幅 W・高さ H・奥行き D の箱
float roomLum(vec3 o, vec3 d, float W, float H, float D, int cls, float seed) {
  float tx = d.x > 1e-4 ? (W - o.x) / d.x : (d.x < -1e-4 ? -o.x / d.x : 1e9);
  float ty = d.y > 1e-4 ? (H - o.y) / d.y : (d.y < -1e-4 ? -o.y / d.y : 1e9);
  float tz = D / d.z;
  float t = min(tx, min(ty, tz));
  vec3 q = o + d * t;
  float lum;
  if (t >= tz) {                                           // 奥の壁
    lum = 0.5 + 0.3 * q.y / H;
    float fx = fract(seed * 7.3) * 0.5 + 0.08;
    float obj = step(fx, q.x / W) * step(q.x / W, fx + 0.3) * step(q.y / H, 0.25 + 0.45 * fract(seed * 5.1));
    lum *= 1.0 - 0.45 * obj;                               // 棚・扉・家具の影
  } else if (t >= ty) {
    if (d.y > 0.0) {                                       // 天井と照明器具
      float pan;
      if (cls == 4 || cls == 3 || cls == 0 || cls == 7)
        pan = smoothstep(0.8, 0.45, length(vec2(q.x - W * 0.5, q.z - D * 0.45)));       // 丸い天井灯
      else {
        vec2 g = fract(vec2(q.x / 1.7, q.z / 2.0));                                      // 蛍光灯・LED パネルの列
        pan = step(0.18, g.x) * step(g.x, 0.82) * step(0.38, g.y) * step(g.y, 0.62);
      }
      lum = 0.6 + 0.85 * pan;
    } else lum = 0.3;                                      // 床
  } else lum = 0.46 + 0.22 * q.y / H;                      // 横の壁
  return lum * (1.0 - 0.28 * q.z / D);
}

// 夜の窓明かり
vec3 windowNight(Win w, vec3 p, vec3 n, float dist, int cls, float bh, float fh) {
  float fwm = max(w.fw.x, w.fw.y);
  float far = smoothstep(0.3, 0.9, fwm);                   // 窓が画素より小さい → 平均の明るさへ
  float detail = 1.0 - smoothstep(0.02, 0.14, fwm);        // 近いときだけ部屋の中を描く
  // 部屋（何マスかで 1 部屋）
  float rn = (cls == 1) ? 3.0 : (cls == 2 || cls == 9) ? 4.0 : (cls == 6 || cls == 5) ? 2.0 : 1.0;
  if (w.gnd > 0.5 && cls != 4) rn = max(rn, 2.0);
  vec2 room = vec2(floor(w.cell.x / rn), w.cell.y);
  float r = hash(room + vec2(w.side * 17.0, fh * 61.0));
  float r2 = fract(r * 57.31), r3 = fract(r * 131.7), r4 = fract(r * 311.3);
  float act = fract(fh * 17.77);                           // 建物ごとの活動の度合い
  float lo = 0.25, hi = 0.6, floorP = 0.0, bright = 0.85, curP = 0.35;
  if (cls == 1) { lo = 0.25; hi = 0.75; floorP = 0.55; bright = 1.0; curP = 0.2; }
  else if (cls == 2) { lo = 0.45; hi = 0.85; floorP = 0.5; bright = 1.15; curP = 0.05; }
  else if (cls == 3) { lo = 0.3; hi = 0.62; bright = 0.75; curP = 0.6; }
  else if (cls == 4) { lo = 0.3; hi = 0.58; bright = 0.8; curP = 0.65; }
  else if (cls == 5) { lo = 0.02; hi = 0.12; floorP = 0.06; bright = 0.8; curP = 0.1; }
  else if (cls == 6) { lo = 0.3; hi = 0.6; floorP = 0.3; bright = 0.9; curP = 0.35; }
  else if (cls == 7) { lo = 0.5; hi = 0.85; bright = 0.8; curP = 0.1; }
  else if (cls == 8) { lo = 0.9; hi = 1.0; bright = 0.5; curP = 0.0; }
  else if (cls == 9) { lo = 0.7; hi = 0.95; floorP = 0.6; bright = 1.1; curP = 0.0; }
  float ratio = mix(lo, hi, act);
  if (cls == 2) ratio *= clamp(1.25 - w.cell.y * 0.09, 0.25, 1.0);          // 店は下の階ほど営業中
  float floorOn = step(1.0 - floorP * (0.5 + act), hash(vec2(w.cell.y, w.side) + fh * 29.0));
  float litP = floorP > 0.0 ? mix(ratio * 0.25, 0.92, floorOn) : ratio;     // オフィスなどは階ごとに点く
  if (w.gnd > 0.5) {
    litP = (cls == 2 || cls == 7 || cls == 9) ? 0.92 : (cls == 1 || cls == 3 || cls == 6) ? 0.75 :
           cls == 4 ? 0.3 : (cls == 5 || cls == 8) ? 0.2 : 0.55;
    bright *= (cls == 2 || cls == 7) ? 0.92 : 0.85; curP = 0.0;
  }
  float lit = step(1.0 - litP, r);
  // 色: オフィス・ホテルなどは建物でそろい、住宅などは部屋ごとに違う
  bool same = cls == 1 || cls == 3 || cls == 5 || cls == 6 || cls == 8 || cls == 9;
  vec3 lc = lampColor(cls, same ? fract(fh * 91.3 + step(0.85, r2) * r3) : r2);
  // 部屋の中
  float W = w.cs.x * rn, H = w.cs.y;
  float lum = 0.62;
  vec3 vd = normalize(p - uCam);
  if (detail > 0.0) {
    float D = ((cls == 4 || cls == 3) ? 4.5 : 7.0) * (0.8 + 0.4 * r4) * (w.gnd > 0.5 ? 1.4 : 1.0);
    vec3 d = vec3(dot(vd.xz, w.tg), vd.y, max(-dot(vd, n), 0.03));
    vec3 o = vec3((w.cell.x - room.x * rn + w.f.x) * w.cs.x, w.f.y * H, 0.0);
    lum = mix(lum, roomLum(o, d, W, H, D, cls, r), detail);
  }
  // カーテン・ブラインド
  vec2 u = clamp((w.f - w.rc.xz) / (w.rc.yw - w.rc.xz), 0.0, 1.0);
  float cr = hash(w.cell + vec2(w.side * 5.0, fh * 33.0));
  float cover = 0.0;
  bool blind = cls == 1 || cls == 6 || cls == 5;
  if (cr < curP * 0.55) cover = 1.0;                                          // 閉めている
  else if (cr < curP) {                                                       // 半分閉めている
    float amt = 0.3 + 0.5 * fract(cr * 91.0);
    cover = blind ? step(1.0 - amt, u.y) : step(1.0 - amt, abs(u.x - 0.5) * 2.0);
    cover = mix(cover, amt, far);
  }
  float pat = blind ? 0.72 + 0.28 * step(0.45, fract(u.y * (w.rc.w - w.rc.z) * H * 16.0))
                    : 0.8 + 0.2 * sin(u.x * (w.rc.y - w.rc.x) * w.cs.x * 22.0 + cr * 40.0);
  pat = mix(0.86, pat, detail);
  vec3 curCol = blind ? vec3(0.92, 0.93, 0.9) : mix(vec3(1.0, 0.9, 0.74), mix(vec3(0.95, 0.8, 0.72), vec3(0.82, 0.92, 0.84), step(0.6, fract(cr * 13.0))), step(0.55, fract(cr * 7.0)));
  vec3 e = lc * mix(vec3(lum), curCol * pat * 0.5, cover) * bright * (0.62 + 0.5 * r3);
  // 住宅: ベランダの腰壁で窓の下が隠れる。消えた部屋にテレビの青い光
  if (cls == 4 && w.gnd < 0.5) {
    if (fract(fh * 5.3) < 0.7) e *= mix(0.12, 1.0, smoothstep(0.36 - w.fw.y, 0.36 + w.fw.y, w.f.y));
    if (lit < 0.5 && r3 > 0.82) {
      e = vec3(0.4, 0.55, 1.0) * (0.16 + 0.07 * sin(uTime * 6.0 + r * 40.0) + 0.05 * sin(uTime * 17.0 + r * 9.0)) * (1.0 - far);
      lit = 1.0;
    }
  }
  if (cls == 8) e = lc * 0.42 * (0.8 + 0.2 * r3);                             // 駐車場: 蛍光灯の帯
  float avg = (w.rc.y - w.rc.x) * (w.rc.w - w.rc.z);
  float m = mix(w.mask * (1.0 - 0.85 * w.frame), avg, far);
  e *= m * mix(lit, litP, far * 0.85);
  e *= 1.0 + 1.5 * far;                                    // 遠くの小さな窓は、目に映るにじみの分だけ明るく見える
  return e;
}

// 看板の文字に見える模様: 3×3 の升目に縦棒・横棒を置く
float glyph(vec2 uv, float seed) {
  vec2 c = floor(uv), g = fract(uv) * 3.0, gi = floor(g), gf = fract(g);
  float s = seed + c.x * 17.3 + c.y * 31.7;
  float hb = step(0.45, hash(gi + s)) * step(abs(gf.y - 0.5), 0.2);
  float vb = step(0.45, hash(gi + s + 7.7)) * step(abs(gf.x - 0.5), 0.2);
  vec2 m = fract(uv);
  return max(hb, vb) * step(0.12, m.x) * step(m.x, 0.88) * step(0.1, m.y) * step(m.y, 0.9);
}

// 飲食店街・商業ビルの袖看板の列と店先の看板の帯（夜に内側から光る）
vec3 signLights(Win w, float h, int cls, float bh, float fh) {
  float pSign = cls == 7 ? 0.75 : cls == 2 ? 0.3 : 0.0;
  if (pSign <= 0.0) return vec3(0.0);
  float fwm = max(w.fw.x, w.fw.y);
  float detail = 1.0 - smoothstep(0.03, 0.2, fwm);
  vec3 e = vec3(0.0);
  // 縦の列: 幅 0.9 m の看板を 2〜3 m ごとに積む
  float per = 6.5 + 6.0 * fract(fh * 3.7);
  float ci = floor(w.along / per), cu = (w.along / per - ci) * per;
  float cseed = hash(vec2(ci, w.side) + fh * 47.0);
  float top = min(bh - 1.2, 4.2 + 22.0 * fract(cseed * 9.1));
  if (cseed < pSign && cu > 0.8 && cu < 1.7 && h > 4.2 && h < top) {
    float ph = 1.7 + 1.2 * fract(cseed * 5.3);
    float pi = floor((h - 4.2) / ph), pv = fract((h - 4.2) / ph), pu = (cu - 0.8) / 0.9;
    float s = hash(vec2(pi, ci) + cseed * 71.0);
    int k = int(s * 8.99);
    vec3 bg = k == 0 ? vec3(1.0, 0.98, 0.94) : k == 1 ? vec3(0.95, 0.12, 0.1) : k == 2 ? vec3(1.0, 0.82, 0.1) :
              k == 3 ? vec3(0.1, 0.3, 0.95) : k == 4 ? vec3(0.08, 0.6, 0.3) : k == 5 ? vec3(0.06, 0.06, 0.08) :
              k == 6 ? vec3(1.0, 0.35, 0.6) : k == 7 ? vec3(1.0, 0.5, 0.1) : vec3(0.98, 0.96, 0.9);
    vec3 fg = (k == 0 || k == 8) ? (fract(s * 7.0) < 0.5 ? vec3(0.85, 0.1, 0.1) : vec3(0.08)) :
              k == 2 ? vec3(0.1) : k == 5 ? vec3(1.0, 0.8, 0.2) : vec3(1.0);
    float nch = floor(ph / 0.62);                             // 縦書きの文字数
    float ink = glyph(vec2((pu - 0.14) / 0.72, (pv - 0.06) / 0.88 * nch), s * 91.0) * step(0.14, pu) * step(pu, 0.86);
    ink *= step(0.06, pv) * step(pv, 0.94) * detail;
    float border = step(0.04, pu) * step(pu, 0.96) * step(0.03, pv) * step(pv, 0.97);
    e = mix(bg, fg, ink * 0.9) * border * step(0.12, s) * 1.15;
  }
  // 1 階の上の看板の帯
  if (h > 3.15 && h < 4.05) {
    float bw = 3.5 + 4.0 * fract(fh * 11.3);
    float bi = floor(w.along / bw), bu = fract(w.along / bw), bv = (h - 3.15) / 0.9;
    float s = hash(vec2(bi, w.side * 3.0) + fh * 13.0);
    if (s < pSign + 0.15) {
      int k = int(fract(s * 37.0) * 5.99);
      vec3 bg = k == 0 ? vec3(1.0, 0.98, 0.94) : k == 1 ? vec3(0.9, 0.12, 0.1) : k == 2 ? vec3(1.0, 0.8, 0.12) :
                k == 3 ? vec3(0.1, 0.25, 0.7) : k == 4 ? vec3(0.07, 0.07, 0.08) : vec3(0.1, 0.5, 0.28);
      vec3 fg = k == 0 ? vec3(0.1) : k == 2 ? vec3(0.75, 0.1, 0.1) : k == 4 ? vec3(1.0, 0.85, 0.4) : vec3(1.0);
      float nch = floor(bw * 0.5 / 0.6);                      // 横書きの文字数（帯の中央半分に）
      float ink = glyph(vec2((bu - 0.25) / 0.5 * nch, (bv - 0.2) / 0.6), s * 57.0) * step(0.2, bv) * step(bv, 0.8);
      ink *= step(0.25, bu) * step(bu, 0.75) * detail;
      float border = step(0.02, bu) * step(bu, 0.98) * step(0.06, bv) * step(bv, 0.94);
      e = mix(bg, fg, ink * 0.9) * border * 1.1;
    }
  }
  return e;
}

//@WET
//@SKY
//@LIGHT
""" + sky_shaders.LOOKUP + shadow_detail.NEAR + water_shaders.SURFACE + night_lights.LIGHTING + """
//@CITY_MATERIALS
""" + water_shaders.RETURN_LIGHT + """
vec3 skyC(vec3 c) { return mix(c, uZenith * 1.12, uOvercast); }      // 空の映り込みの色（曇りの日は灰色）
float shadowAt() {
  if (!uShadowOn) return 1.0;
  vec3 p = vLight.xyz / vLight.w * 0.5 + 0.5;
  if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
  vec2 ts = 1.0 / vec2(textureSize(uShadow, 0));
  float s = 0.0;
  int r = clamp(uPcf, 0, 2);
  for (int i = -r; i <= r; i++) for (int j = -r; j <= r; j++)
    s += texture(uShadow, vec3(p.xy + vec2(i, j) * ts, p.z - uShadowBias));
  float edge = min(min(p.x, 1.0 - p.x), min(p.y, 1.0 - p.y));
  return mix(1.0, s / float((2 * r + 1) * (2 * r + 1)), smoothstep(0.0, 0.04, edge));   // 影の範囲の端はなめらかに消す
}

void main() {
  float dd = uDraw > 0.0 ? length(vPos - uDrawC) : 0.0;
  if (uPlaneClip.y > .5 && dot(uPlaneClip,vec4(vPos,1.)) < .018) discard;
  if (dd > uDraw) discard;                       // 描画距離の外は描かない
  vec3 n = normalize(vNor);
  vec3 toCam = uCam - vPos;
  float dist = length(toCam);
  if (uTreeRange > .0 && uLayer == 5 && vCol.g > vCol.r * 1.06 && dist < uTreeRange) {
    float cover = smoothstep(.72*uTreeRange,.95*uTreeRange,dist);
    if (cover < .001 || cover < fract(dot(floor(vPos*15.),vec3(.75487,.56984,.87654)))) discard;
  }
  vec3 v = toCam / max(dist, 1e-4);
  float exposed = 1.;
  if (uSapporo && uRoof.w>.0 && uLayer!=5 && uLayer!=13) exposed=outsideRoof(vPos,n);
  float wet = uWet*(.12+.88*exposed);
  float sunUp = clamp(uSunDir.y * 3.0, 0.0, 1.0);
  float sh = shadowAt();
  if (uSapporo && uShadowOn) sh = visibility(vPos,n,sh,true);
  sh = mix(sh, 0.6, uOvercast * 0.9);     // 曇りの日は影がほとんど出ない
  if (uSapporo && uOvercast < .985) {
    // 地表から太陽を見上げた線が雲層と交差する位置。窓や水面に映る雲と同じものを使う。
    vec3 ray = uSunDir * max(700., 1610.-vPos.y) / max(.045, uSunDir.y);
    float light = dome(normalize(ray - toCam)).a;
    sh *= mix(mix(light,.48 + .52*light,smoothstep(.016,.146,uSunDir.y)), 1., uOvercast);
    sunUp = smoothstep(.0, .097, uSunDir.y);
  } else if (!uSapporo && uShade >= 4 && uOvercast < 0.99 && uNight < 0.5) sh *= 1.0 - 0.5 * cloudShade(vPos) * (1.0 - uOvercast);
  int gmat = -1;                                          // 地面の材質の番号（地面でなければ -1）
  float gnd = 0.0;                                        // 1 = 地面（上を向いた面）
  float reflM = 0.0;                                      // 鏡のような面（ガラス・車・水面）が映す強さ（シェーダー「リアル」以上）
  float reflRough = .13;
  int rtype = 0;                                          // その面の種類: 1 = ガラス・車, 2 = 水面
  vec3 rnorm = n;                                         // 映り込みに使う面の向き（ガラスは板ごとにわずかに傾く）
  vec3 col;
  vec3 alb = vec3(0.0), emis = vec3(0.0);
  vec3 gbump = vec3(0.0);
  float px = uSapporo ? max(length(dFdx(vPos)), length(dFdy(vPos))) : .0;
  vec2 waterDx = dFdx(vPos.xz), waterDy = dFdy(vPos.xz);
  float shoreM = -10.;
  float paneMask = .0, sashMask = .0, coating = .0;
  vec3 glassN = n;
  // 夜の光と地面の高さ
  vec2 luv = vec2((vPos.x - uLightB.x) / (uLightB.z - uLightB.x), (uLightB.w + vPos.z) / (uLightB.w - uLightB.y));
  vec4 lm = textureLod(uLightMap, luv, 0.0);
  float inb = step(0.0, luv.x) * step(luv.x, 1.0) * step(0.0, luv.y) * step(luv.y, 1.0);
  float gz = lm.a * 255.0 / uGround.y - uGround.x;
  float hag = vPos.y - gz;                                   // 地面からの高さ
  int cls = 0, finish = 0; float bh = 0.0, hb = hag;
  float fid = floor(vFeat + 0.5);
  float fh = fract(fid * 0.6180339);                         // 建物ごとの乱数
  if (fid > 0.5) {
    int id = int(fid);
    vec4 fi = texelFetch(uFacTex, ivec2(id % 1024, uFeatureRow+id / 1024), 0);
    if (fi.a > 0.5) { cls = int(fi.r + 0.5); bh = fi.g; hb = vPos.y - fi.b; }
    if (uSapporo) finish = int(fi.a);
  }
  bool noWin = abs(vFeat - uNoWin.x) < 0.5 || abs(vFeat - uNoWin.y) < 0.5 || abs(vFeat - uNoWin.z) < 0.5 || abs(vFeat - uNoWin.w) < 0.5;
  bool solid = uLayer == 1 && vCol.a > 0.7 && vCol.a < 0.85;        // 窓を描かない部分（パラペット・塔屋・ベランダ・屋根）
  bool wall = uLayer == 1 && abs(n.y) < 0.45 && fid > 0.5 && !noWin && !solid && uTint.a <= 0.0 && hb > 0.05;
  int lay = (uStyled > 0.5 && (cls == 4 || cls == 0) && bh < 10.5) ? 10 : cls;   // 窓の割り付け（低い住宅は戸建て）
  // 建物ごとの窓割り: 頂点色の α が 255 = その建物の窓割り、1〜170 = 表の番号を直接
  bool fac = false; vec4 f0 = vec4(0.0), f1 = vec4(0.0), f2 = vec4(0.0);
  if (uFacade > 0.5 && uLayer == 1 && fid > 0.5) {
    int a = int(vCol.a * 255.0 + 0.5);
    int si = a >= 255 ? 256 + int(fid) : (a >= 1 && a <= 170) ? a : -1;
    if (si >= 0) {
      int k = si * 3;
      f2 = texelFetch(uFacTex, ivec2((k + 2) % 1024, (k + 2) / 1024), 0);
      if (f2.x > 0.0) {
        fac = true;
        f0 = texelFetch(uFacTex, ivec2(k % 1024, k / 1024), 0);
        f1 = texelFetch(uFacTex, ivec2((k + 1) % 1024, (k + 1) / 1024), 0);
      }
    }
  }
  if (uMode == 1) {
    vec3 photo = texture(uTex, vUv).rgb;
    float wet = 0.0, wedge = 1.0;
    if (uGroundModel > 0.5) {
      // 地面のモデル: 材質の色（画像）に、材質ごとの質感を重ねる
      vec2 muv = vec2((vPos.x - uMatB.x) / (uMatB.z - uMatB.x), (uMatB.w + vPos.z) / (uMatB.w - uMatB.y));
      int mat = 0;
      if (muv.x > 0.0 && muv.x < 1.0 && muv.y > 0.0 && muv.y < 1.0) mat = matAt(muv, wedge);
      if (uSapporo && uHasShore && mat > 0) {
        shoreM = coast(muv, vPos.xz);
        if (mat == 15 && shoreM < .0) mat = 9;
        if (shoreM > .0 && (mat == 4 || mat == 9 || mat == 12 || mat == 14 || mat == 17)) mat = 15;
      }
      vec2 e = vec2(vPos.x, -vPos.z);
      float cg = cos(uGridRot), sg = sin(uGridRot);
      photo = groundMat(mat, photo, vPos.xz, vec2(cg * e.x + sg * e.y, -sg * e.x + cg * e.y), dist / max(uDetail, 0.05), gbump);
      if (shoreM > -1.8 && (mat == 4 || mat == 9 || mat == 12 || mat == 14 || mat == 17))
        photo = shoreFinish(photo, -shoreM, px, gbump, vPos.xz);
      gmat = mat;
      wet = mat == 15 ? 1.0 : 0.0;
    } else {
      // 拡大表示時のぼやけ補正: 周囲 4 点との差で輪郭を強調し、近くでは路面の細かな粒を足す
      vec2 tsz = vec2(textureSize(uTex, 0));
      float mag = clamp(1.5 - length(fwidth(vUv) * tsz), 0.0, 1.0);   // 1 = 拡大表示
      if (mag > 0.0) {
        vec2 o = 1.25 / tsz;
        vec3 blur = (texture(uTex, vUv + vec2(o.x, 0)).rgb + texture(uTex, vUv - vec2(o.x, 0)).rgb +
                     texture(uTex, vUv + vec2(0, o.y)).rgb + texture(uTex, vUv - vec2(0, o.y)).rgb) * 0.25;
        photo = clamp(photo + (photo - blur) * 0.4 * mag, 0.0, 1.0);
      }
      float nearF = clamp(1.0 - dist / 60.0, 0.0, 1.0);
      if (nearF > 0.0) {
        float g = vnoise(vPos.xz * 9.0) * 0.5 + vnoise(vPos.xz * 31.0) * 0.5;
        photo *= 1.0 + (g - 0.5) * 0.14 * nearF;
      }
    }
    gnd = 1.0;
    if (gmat < 0) gmat = 0;
    col = photo * mix(vec3(0.62, 0.66, 0.74), vec3(1.06, 1.03, 0.98), sh * sunUp);
    if (uGroundModel > 0.5 && uShade >= 1) col = groundRelief(col, gbump, v, sh * sunUp);
    alb = photo;
    if (wet > 0.5 && !uSapporo) {                                        // 川・池・水路
      // 流れ: 川の流れの画像（向き・岸からの距離・速さ）から。画像のない地図は、ゆるい一定の向き
      vec2 muvw = vec2((vPos.x - uMatB.x) / (uMatB.z - uMatB.x), (uMatB.w + vPos.z) / (uMatB.w - uMatB.y));
      vec2 fe = vec2(0.6, -0.8);
      float spd = 0.0, dep = 1.0 + 8.0 * smoothstep(0.0, 0.9, wedge);
      if (uHasFlow > 0.5) {
        vec4 fm = textureLod(uFlowMap, muvw, 0.0);
        if (fm.a > 0.004) fe = fm.rg * 2.0 - 1.0;
        spd = fm.a;
        dep = fm.b * 255.0 / 6.0;
      }
      vec2 fd = normalize(vec2(fe.x, -fe.y) + 1e-5), fp = vec2(-fd.y, fd.x);     // 地図の xz（z は南が +）
      vec2 vel = fd * (0.12 + 0.75 * spd);                                         // 流れの速さ（m/s）
      float wnear = clamp(1.0 - dist / 160.0, 0.0, 1.0), wmid = clamp(1.0 - dist / 650.0, 0.0, 1.0);
      // 波の模様を流れに乗せて動かす。2 つの位相を交互に混ぜて、模様が伸びきらないようにする
      float TP = 7.0, ph0 = fract(uTime / TP), ph1 = fract(uTime / TP + 0.5);
      float bl = abs(ph0 - 0.5) * 2.0;
      vec2 dn = vec2(0.0);
      for (int k = 0; k < 2; k++) {
        float ph = k == 0 ? ph0 : ph1;
        vec2 p = vPos.xz - vel * ph * TP + float(k) * vec2(13.7, 7.1);
        vec2 pa = vec2(dot(p, fd) * 0.65, dot(p, fp));                         // 流れの向きに少し伸びた波
        vec2 g = vec2(0.0);
        vec2 q = pa * 0.33;
        g += vec2(vnoise(q + vec2(0.3, 0.0)) - vnoise(q - vec2(0.3, 0.0)), vnoise(q + vec2(0.0, 0.3)) - vnoise(q - vec2(0.0, 0.3))) * 0.20 * mix(0.45, 1.0, wmid);
        q = pa * 1.15 + 3.1;
        g += vec2(vnoise(q + vec2(0.3, 0.0)) - vnoise(q - vec2(0.3, 0.0)), vnoise(q + vec2(0.0, 0.3)) - vnoise(q - vec2(0.0, 0.3))) * 0.13 * wmid;
        q = pa * 3.4 + 7.7;
        g += vec2(vnoise(q + vec2(0.3, 0.0)) - vnoise(q - vec2(0.3, 0.0)), vnoise(q + vec2(0.0, 0.3)) - vnoise(q - vec2(0.0, 0.3))) * 0.08 * wnear;
        dn += (fd * g.x * 0.65 + fp * g.y) * (k == 0 ? 1.0 - bl : bl);
      }
      vec2 qw = vPos.xz * 1.9 + vec2(uTime * 0.31, -uTime * 0.23);                // 風のさざ波（池にも）
      dn += vec2(vnoise(qw + vec2(0.3, 0.0)) - vnoise(qw - vec2(0.3, 0.0)), vnoise(qw + vec2(0.0, 0.3)) - vnoise(qw - vec2(0.0, 0.3))) * 0.06 * wnear;
      vec3 wn = normalize(vec3(dn.x, 1.0, dn.y));
      rnorm = wn;
      vec3 rw = reflect(-v, wn);
      float fw_ = 0.02 + 0.98 * pow(1.0 - max(dot(v, wn), 0.0), 5.0);
      vec3 skyw = mix(uHorizon, skyC(vec3(0.3, 0.52, 0.85)) * (1.0 - uNight) + uHorizon * uNight, clamp(rw.y * 1.6, 0.0, 1.0));
      // 水の色: 岸の近くは浅くて濁った緑、流れの中ほどは深い青緑。日なたでは水の中で散った光が少し明るく見える
      vec3 lw = mix(vec3(0.5, 0.55, 0.65), vec3(1.0), sh * sunUp) * (1.0 - 0.75 * uNight);
      float dk = smoothstep(0.3, 14.0, dep);
      vec3 body = mix(vec3(0.24, 0.31, 0.26), vec3(0.05, 0.15, 0.20), dk) * lw;
      body += vec3(0.015, 0.05, 0.05) * sh * sunUp * (1.0 - fw_) * (0.6 + 0.4 * dk);
      if (uShade >= 3 && uSSR > 0.5) { col = body * (1.0 - fw_ * 0.85); reflM = fw_ * 0.85; rtype = 2; }     // 水面に街並みを映す（仕上げで足す）
      else col = mix(body, skyw, fw_ * 0.85);
      // 太陽: 波の面の鏡面反射と、細かな波の面が太陽を映して瞬くきらめき
      float spec;
      if (uShade >= 2) spec = min(ggxSpec(wn, v, uSunDir, 0.07 + 0.13 * (1.0 - wnear), 0.02), 40.0) * 0.10;
      else spec = pow(max(dot(wn, normalize(uSunDir + v)), 0.0), 220.0) * 0.9;
      if (uShade >= 1 && dist < 450.0) {
        // 細かな波（流れに乗って動き、少しずつ形が変わる）の面の向きで、太陽を映す点だけを光らせる
        vec2 pg = (vPos.xz - vel * uTime) * 6.5 + vec2(uTime * 0.8, -uTime * 0.6);
        vec2 hg = vec2(vnoise(pg + vec2(0.3, 0.0)) - vnoise(pg - vec2(0.3, 0.0)), vnoise(pg + vec2(0.0, 0.3)) - vnoise(pg - vec2(0.0, 0.3)));
        vec2 pg2 = pg * 2.3 + 5.1 - vec2(uTime * 1.3, uTime * 0.9);
        hg += vec2(vnoise(pg2 + vec2(0.3, 0.0)) - vnoise(pg2 - vec2(0.3, 0.0)), vnoise(pg2 + vec2(0.0, 0.3)) - vnoise(pg2 - vec2(0.0, 0.3))) * 0.6;
        vec3 gn = normalize(wn + vec3(hg.x, 0.0, hg.y) * 0.55);
        float gl = pow(max(dot(reflect(-v, gn), uSunDir), 0.0), 1400.0);
        float far = clamp(1.0 - dist / 450.0, 0.0, 1.0);
        float aa = clamp(1.6 - length(fwidth(pg2)) * 2.2, 0.0, 1.0);       // 波が画素より細かい遠くでは出さない（ちらつき防止）
        spec += gl * 7.0 * far * far * aa;
      }
      col += uSunCol * spec * sh * sunUp;
      // 流れの筋（泡の帯）と、岸に寄せる白い泡
      vec2 pf = vPos.xz - vel * uTime;
      float streak = smoothstep(0.72, 0.95, vnoise(vec2(dot(vPos.xz, fp) * 0.45, dot(pf, fd) * 0.09)) * (0.55 + 0.45 * vnoise(pf * 0.21))) * spd * 0.07 * wmid;
      float foam = (1.0 - smoothstep(0.15, 1.0, dep)) * smoothstep(0.45, 0.78, vnoise(pf * 1.7)) * 0.45 * wnear * uHasFlow;
      col = mix(col, vec3(0.84, 0.86, 0.84) * lw, clamp(streak + foam, 0.0, 0.6));
      if (uHasFlow < 0.5) col = mix(col, col * 0.55 + vec3(0.10, 0.10, 0.09), (1.0 - smoothstep(0.0, 0.22, wedge)) * 0.8);   // 水ぎわの濡れた護岸
      alb = body * 0.5;
    }
  } else if (uMode == 3) {
    // 看板: 昼は普通に照らされ、夕方〜夜は内照式で光る
    vec3 photo = texture(uTex, vUv).rgb;
    float diff = max(dot(n, uSunDir), 0.0);
    vec3 hemi = mix(vec3(0.62, 0.64, 0.7), vec3(0.78, 0.8, 0.85), n.y * 0.5 + 0.5);
    float glow = 1.0 - sunUp;
    col = photo * (hemi * mix(1.0, 0.35, glow) + uSunCol * diff * sh * 0.45) + photo * glow * 0.95;
    alb = photo * 0.3; emis = photo * 1.25;
  } else if (uMode == 4) {
    // 街路（車道・歩道・芝生）: 材質の色に航空写真の濃淡を混ぜる。α = 写真を混ぜる割合
    vec3 m;
    if (uGroundModel > 0.5) {
      // 新しい地図: α = 材質の番号、UV = 模様の座標（m）
      m = groundMat(int(vCol.a * 255.0 + 0.5), vCol.rgb, vPos.xz, vUv, dist / max(uDetail, 0.05), gbump);
      gmat = int(vCol.a * 255.0 + 0.5);
    } else {
      vec3 photo = texture(uTex, vUv).rgb;
      float lp = dot(photo, vec3(0.3, 0.55, 0.15));
      m = mix(vCol.rgb * (0.72 + 0.6 * lp), photo, vCol.a);
      float nearF = clamp(1.0 - dist / 80.0, 0.0, 1.0);
      if (nearF > 0.0) m *= 1.0 + (vnoise(vPos.xz * 7.0) * 0.5 + vnoise(vPos.xz * 23.0) * 0.5 - 0.5) * 0.18 * nearF;
    }
    vec3 up = mix(vec3(0.62, 0.66, 0.74), vec3(1.06, 1.03, 0.98), sh * sunUp);
    vec3 hemi = mix(uAmb * vec3(0.55, 0.52, 0.5), uAmb, n.y * 0.5 + 0.5) + uSunCol * max(dot(n, uSunDir), 0.0) * sh;
    col = m * mix(hemi, up, clamp(n.y, 0.0, 1.0));
    if (uGroundModel > 0.5 && n.y > 0.7 && uShade >= 1) col = groundRelief(col, gbump, v, sh * sunUp);
    alb = m;
    gnd = step(0.7, n.y);
    if (gmat < 0) gmat = 0;
  } else if (uMode == 2) {
    vec3 photo = texture(uTex, vUv).rgb;
    vec2 tsz = vec2(textureSize(uTex, 0));
    float mag = clamp(1.5 - length(fwidth(vUv) * tsz), 0.0, 1.0);   // 近づいて拡大表示のとき輪郭を強調
    if (mag > 0.0) {
      vec2 o = 1.0 / tsz;
      vec3 blur = (texture(uTex, vUv + vec2(o.x, 0)).rgb + texture(uTex, vUv - vec2(o.x, 0)).rgb +
                   texture(uTex, vUv + vec2(0, o.y)).rgb + texture(uTex, vUv - vec2(0, o.y)).rgb) * 0.25;
      photo = clamp(photo + (photo - blur) * 0.5 * mag, 0.0, 1.0);
      // 近くでは壁の細かな粒とタイルの目地を足して、写真のぼけを目立たなくする
      float nearF = clamp(1.0 - dist / 90.0, 0.0, 1.0) * mag;
      if (nearF > 0.0 && abs(n.y) < 0.45) {
        vec2 tg = normalize(vec2(-n.z, n.x) + 1e-5);
        vec2 q = vec2(dot(vPos.xz, tg), vPos.y);
        float g = vnoise(q * 14.0) * 0.5 + vnoise(q * 47.0) * 0.5;
        float joint = max(1.0 - smoothstep(0.0, 0.06, abs(fract(q.y / 0.45) - 0.5) * 2.0 * 0.45),
                          1.0 - smoothstep(0.0, 0.06, abs(fract(q.x / 0.9) - 0.5) * 2.0 * 0.9));
        photo *= 1.0 + ((g - 0.5) * 0.10 - joint * 0.03) * nearF;
      }
    }
    if (uShade >= 3) {
      // PLATEAU の壁面写真は、撮影時の空の色で全体に青みがかっている。青に寄った色だけを中立に戻す
      float pl = dot(photo, vec3(0.3, 0.55, 0.15));
      float blu = clamp((photo.b - max(photo.r, photo.g)) * 4.0, 0.0, 1.0);
      photo = mix(photo, mix(vec3(pl), photo, 0.55) * vec3(1.02, 1.0, 0.95), blu * 0.7);
    }
    float diff = max(dot(n, uSunDir), 0.0);
    vec3 hemi = mix(vec3(0.58, 0.6, 0.66), vec3(0.72, 0.74, 0.8), n.y * 0.5 + 0.5);
    if (uShade >= 3) hemi *= dot(uAmb, vec3(0.3, 0.55, 0.15)) / 0.455;   // 空の明るさ（時刻・天気）に合わせる
    col = photo * (hemi + uSunCol * diff * sh * (uShade >= 3 ? 0.66 : 0.55)) * 1.05;
    // 写真の暗いところ（窓ガラス）に空の映り込みをうっすら足す
    float glassy = smoothstep(0.42, 0.12, dot(photo, vec3(0.3, 0.55, 0.15))) * step(abs(n.y), 0.4);
    if (glassy > 0.0 && uShade >= 1 && !uSapporo) {
      vec3 r = reflect(-v, n);
      float fres = pow(1.0 - max(dot(v, n), 0.0), 3.0);
      float kq = glassy * (uShade >= 3 ? 0.16 + 0.62 * fres : 0.04 + 0.3 * fres) * (1.0 - uNight);
      if (uShade >= 3 && uSSR > 0.5) { reflM = kq; rtype = 1; col *= 1.0 - kq * 0.65; }   // 中が暗いガラスは、映り込みが主になる
      else col += kq * mix(uHorizon, skyC(vec3(0.55, 0.7, 0.9)), clamp(r.y * 2.0, 0.0, 1.0));
      if (uShade >= 3) col += glassy * min(ggxSpec(n, v, uSunDir, 0.2, 0.06), 5.0) * sh * uSunCol * 0.6;   // ガラスに映る太陽
    }
    if (abs(n.y) < 0.45) { float ao = mix(0.8, 1.0, smoothstep(0.0, 3.5, hag)); col *= ao; photo *= ao; }   // 足元の陰
    alb = photo;
    if (uNight > 0.0 && wall && !uSapporo) {
      Win w = winLayout(vPos, n, hb, lay, fh);
      emis = windowNight(w, vPos, n, dist, cls, bh, fh);
      vec3 sg = signLights(w, hb, cls, bh, fh);
      if (dot(sg, sg) > 0.0) emis = sg;
    }
    if (uSel > 0.0 && abs(vFeat - uSel) < 0.5) col = mix(col, vec3(1.0, 0.55, 0.12), 0.45);
  } else {
    vec3 base = uTint.a > 0.0 ? uTint.rgb : vCol.rgb;
    float glass = 0.0, gloss = 0.0;
    vec2 gcell = vec2(0.0);
    bool lampPart = uLayer != 5 && vCol.a > 0.9 && vCol.a < 0.998 && uTint.a <= 0.0;   // 街灯の灯具・車の灯・信号（夜に光る）
    bool spray = uLayer == 4 && lampPart;                                // 噴水の水しぶき（α: 254 吹き上げ・252 落ちる水・250 水面の泡）
    bool leaf = uLayer == 5 && vCol.g > vCol.r * 1.06;
    if (spray) {
      if (uSnow > 0.5 && uSnowOpt2.z > 0.5) discard;                     // 水面が凍る季節は、噴水を止めてある
      // 近くでは独立した水滴が放物線を描く。着水部分の泡だけを元の形状に残す。
      if (uSapporo && vCol.a > .984 && dist < 151. && nearestBasin(vPos).w > .0) discard;
      float jit = hash(gl_FragCoord.xy + fract(uTime) * 61.0);
      if (vCol.a > 0.984) {
        // 水の筋: 流れに沿って模様を動かし、すき間を抜く（吹き上げは上へ、落ちる水は下へ流れる）
        float up = vCol.a > 0.992 ? 1.0 : -1.0;
        vec3 q = vec3(vPos.x * 8.0, vPos.y * 2.0 - up * uTime * 3.6, vPos.z * 8.0);
        float st = noise3(q) * 0.6 + noise3(q * 2.7 + 5.0) * 0.4;
        float thr = up > 0.0 ? 0.30 : 0.44;
        if (st < thr - 0.07 + 0.14 * jit) discard;
        base = mix(vec3(0.66, 0.78, 0.88), vec3(1.0), smoothstep(thr, 0.82, st));
      } else {
        // 水面の泡: 落ちた水のまわりで、わき立つように入れ替わる
        float fm = noise3(vec3(vPos.xz * 6.0, uTime * 2.4)) * 0.65 + noise3(vec3(vPos.xz * 15.0, uTime * 3.7 + 9.0)) * 0.35;
        if (fm < 0.40 + 0.12 * jit) discard;
        base = vec3(0.90, 0.95, 1.0);
      }
    }
    if (leaf) {
      // 葉: 輪郭を葉むらの形に欠かし、葉のかたまりごとの濃淡を付ける
      float nz = noise3(vPos * 2.1) * 0.6 + noise3(vPos * 5.7) * 0.4;
      if (uSapporo && vCol.b < vCol.r*1.1) base = seasonTint(base,nz-.5);
      float lod = clamp(1.4 - dist / 500.0, 0.0, 1.0);
      if (abs(dot(n, v)) < nz * 0.62 * lod) discard;
      base *= 0.74 + 0.52 * noise3(vPos * 1.3 + 7.0);
      if (dist < 160.0) base *= 0.88 + 0.24 * noise3(vPos * 8.0);
      if (uShade >= 2 && dist < 70.0) {
        // 近くの葉: 1 枚ずつの葉を描く（葉ごとに色と向きが違い、葉のすき間からは奥の暗がりや向こうが見える）
        float nearL = clamp(1.25 - dist / 56.0, 0.0, 1.0);
        bool needle = vCol.b >= vCol.r * 1.1;
        vec3 an = abs(n);
        vec2 lp = an.y > 0.62 ? vPos.xz : (an.x > an.z ? vPos.zy : vPos.xy);
        vec2 lc = needle ? leafCells(lp * vec2(15.0, 5.0), 0.16) : leafCells(lp * 10.0, 1.0);
        float aa = clamp(fwidth(lp.x) * 14.0, 0.02, 0.5);
        float inLeaf = smoothstep(0.0, aa, lc.x);
        float cl = noise3(vPos * 2.6 + 21.0);                                        // 葉むらの密なところ・まばらなところ
        if (inLeaf < 0.5 && cl < (needle ? 0.34 : 0.44) * nearL) discard;
        vec3 leafC = base * (0.66 + 0.62 * lc.y) * (0.82 + 0.3 * smoothstep(0.0, 0.5, lc.x));
        leafC = mix(leafC, leafC * vec3(1.12, 1.06, 0.72), step(0.86, lc.y));         // ところどころ黄色みのある葉
        if (needle) leafC *= 1.3;                                                    // 針葉は束になって光を受けるので、少し明るく
        base = mix(base, mix(base * (needle ? 0.55 : 0.36), leafC, inLeaf), nearL);
        n = normalize(n + (vec3(lc.y, fract(lc.y * 7.3), fract(lc.y * 13.7)) - 0.5) * 0.9 * nearL * inLeaf);
      }
      float bare = uSapporo ? uSeason.z : uSnow;
      if (bare > 0.0 && vCol.b < vCol.r * 1.1 && uSnowOpt2.y > 0.5) {
        // 冬の広葉樹: 葉を落として枝だけになる（近くでは枝のすき間から向こうが見える）。針葉樹は緑のまま
        float tw = noise3(vPos * 6.5) * 0.55 + noise3(vPos * 17.0) * 0.45;
        float open = bare * clamp(1.25 - dist / 150.0, 0.0, 1.0);
        if (tw < 0.56 * open) discard;
        base = mix(base, vec3(0.27, 0.23, 0.21) * (0.75 + 0.5 * tw), bare * 0.9);
      }
    }
    if (uLayer == 5 && !leaf && uShade >= 1 && dist < 90.0) {
      // 幹と枝: 樹皮の縦の溝と、まだらな色
      float bk = noise3(vec3(vPos.x * 16.0, vPos.y * 2.2, vPos.z * 16.0)) * 0.65 + noise3(vec3(vPos.x * 41.0, vPos.y * 7.0, vPos.z * 41.0)) * 0.35;
      base *= mix(1.0, 0.62 + 0.76 * bk, clamp(1.3 - dist / 70.0, 0.0, 1.0));
      base *= 0.9 + 0.2 * noise3(vPos * 1.9);
    }
    if (uLayer == 9) gloss = 1.0;
    if (wall) {
      Win w;
      if (fac) w = winFacade(vPos, n, vUv, f0, f1, f2); else w = winLayout(vPos, n, hb, lay, fh);
      if (uWindows) {
        // 壁の質感: 色むら・階の境の目地。窓はガラスと枠
        float fwm = max(w.fw.x, w.fw.y);
        float near = 1.0 - smoothstep(0.05, 0.3, fwm);
        float sat = max(base.r, max(base.g, base.b)) - min(base.r, min(base.g, base.b));
        if (sat < 0.12 && uStyled < 0.5) {                                               // 色の指定がない建物: 建物ごとに外壁の材質を変える
          float t = fract(fh * 23.7);
          vec3 tint = t < 0.22 ? vec3(0.90, 0.90, 0.88) : t < 0.42 ? vec3(0.80, 0.76, 0.69) : t < 0.58 ? vec3(0.66, 0.67, 0.68) :
                      t < 0.70 ? vec3(0.60, 0.44, 0.36) : t < 0.80 ? vec3(0.36, 0.37, 0.40) : t < 0.90 ? vec3(0.84, 0.80, 0.70) :
                      vec3(0.72, 0.62, 0.52);                           // 白タイル・ベージュ・コンクリート・れんが・濃灰・クリーム・茶
          base = tint * (0.8 + 0.4 * dot(base, vec3(0.333)));
        }
        base *= 0.93 + 0.14 * vnoise(vec2(w.along, hb) * 0.3 + fh * 50.0);
        base *= mix(0.8, 1.0, smoothstep(0.0, 3.5, hag));               // 足元の陰
        base *= 1.0 - 0.16 * near * (1.0 - smoothstep(0.0, 0.03, w.f.y));
        vec3 frameCol = fract(fh * 3.1) < 0.5 ? vec3(0.62, 0.63, 0.64) : vec3(0.2, 0.21, 0.23);
        if (fac && f2.a > 0.0) frameCol = vec3(f2.a, f2.a * 1.01, f2.a * 1.03);
        float g = w.mask * mix(1.0, 0.75, smoothstep(0.3, 0.9, fwm));
        if (cls == 4 && lay != 10 && w.gnd < 0.5 && (fac ? (int(f2.z + 0.5) & 4) != 0 : fract(fh * 5.3) < 0.7)) {   // ベランダの腰壁
          float bal = (1.0 - smoothstep(0.36 - w.fw.y, 0.36 + w.fw.y, w.f.y)) * inband(w.f.x, 0.04, 0.96, max(w.fw.x, 1e-4));
          base = mix(base, base * 1.1 + 0.03, bal * 0.85);
          g *= 1.0 - bal;
        }
        if (cls == 8) { base = mix(base, base * 0.25, g); g = 0.0; }      // 駐車場の開口は暗い
        // 窓の奥: 部屋ごとに暗さが違い、カーテンやブラインドを引いた窓もある（夜と同じ窓が閉まっている）
        vec2 wu = clamp((w.f - w.rc.xz) / (w.rc.yw - w.rc.xz), 0.0, 1.0);
        float cr = hash(w.cell + vec2(w.side * 5.0, fh * 33.0));
        bool blind = cls == 1 || cls == 6 || cls == 5;
        float curP = w.gnd > 0.5 ? 0.0 : cls == 4 ? 0.65 : cls == 3 ? 0.6 : cls == 1 ? 0.2 : cls == 6 ? 0.35 :
                     (cls == 2 || cls == 7 || cls == 9) ? 0.08 : cls == 5 ? 0.1 : 0.35;
        float cov = 0.0;
        if (cr < curP) {
          float amt = cr < curP * 0.55 ? 1.0 : 0.3 + 0.5 * fract(cr * 91.0);
          float edge = blind ? wu.y : abs(wu.x - 0.5) * 2.0;
          cov = mix(smoothstep(0.98 - amt, 1.02 - amt, edge), amt, smoothstep(0.1, 0.5, fwm));
        }
        if (fac && (w.rc.y - w.rc.x) * (w.rc.w - w.rc.z) > 0.75) cov *= 0.22;      // ガラス張りの面: ブラインドはうっすら
        vec3 curCol = blind ? vec3(0.80, 0.81, 0.78) : mix(vec3(0.85, 0.80, 0.70), vec3(0.78, 0.82, 0.78), step(0.55, fract(cr * 7.0)));
        if (blind) curCol *= 1.0 - 0.16 * near * step(0.5, fract(wu.y * (w.rc.w - w.rc.z) * w.cs.y * 14.0));
        vec3 inner = (fac ? f1.rgb : vec3(0.13, 0.17, 0.22)) * (fac ? 0.8 + 0.4 * hash(w.cell + vec2(fh * 9.0, w.side)) :
                                                                 0.6 + 0.8 * hash(w.cell + vec2(fh * 9.0, w.side)));
        if (uSapporo && g > .001) {
          // 昼も視線をガラスの奥まで延ばす。覗き込むと床・天井と什器が見え、ブラインドは手前に残る。
          float bays = cls == 1 ? 3. : (cls == 2 || cls == 9) ? 4. : cls == 4 ? 1. : 2.;
          float inside = 1. - smoothstep(.028, .15, fwm);
          if (inside > .0) {
            vec3 d = vec3(-dot(v.xz, w.tg), -v.y, max(dot(v, n), .03));
            vec3 o = vec3((mod(w.cell.x, bays) + w.f.x) * w.cs.x, w.f.y * w.cs.y, .0);
            float light = roomLum(o, d, w.cs.x * bays, w.cs.y, mix(4.5, 7.5, cr), cls, cr);
            inner *= mix(1., .5 + 1.27 * light, inside);
          }
          float edge = min(min(wu.x, 1. - wu.x), min(wu.y, 1. - wu.y));
          inner *= 1. - .31 * inside * (1. - smoothstep(.0, .055, edge));
          // 窓ごとの取り付け角とガラスのわずかなたわみ。窓に固定して視点移動時のちらつきを避ける。
          vec2 id = w.cell + vec2(w.side, fh * 3.);
          vec2 tilt = (vec2(hash(id + 2.3), hash(id + 7.1)) - .5) * .009;
          tilt += (wu - .5) * (.0035 + .005 * cr) * inside;
          glassN = normalize(n + vec3(w.tg.x * tilt.x, tilt.y, w.tg.y * tilt.x));
          paneMask = g * (1. - w.frame);
          sashMask = g * w.frame;
          float coverage = (w.rc.y - w.rc.x) * (w.rc.w - w.rc.z);
          coating = max(smoothstep(.32,.82,coverage), (finish == 2 || finish == 6) ? .87 : .0);
          if (finish == 3 || finish == 4) coating = .08;
          frameCol = mix(frameCol, frameCol * vec3(.96,1.0,1.055), .69);
        }
        inner = mix(inner, curCol * (uSapporo ? .48 : .6), cov);
        base = mix(base, mix(inner, frameCol, w.frame), g);
        glass = g * (1.0 - w.frame);
        gcell = w.cell + vec2(w.side, fh * 3.0);
      }
      if (uNight > 0.0) {
        emis = windowNight(w, vPos, n, dist, cls, bh, fh);
        vec3 sg = signLights(w, hb, cls, bh, fh);
        if (dot(sg, sg) > 0.0) emis = sg;
      }
    } else if (uLayer == 1 && n.y > 0.5 && uTint.a <= 0.0) {
      if (uStyled > 0.5) {
        float nearR = clamp(1.0 - dist / 260.0, 0.0, 1.0);
        if (n.y < 0.992) {
          // 勾配屋根（金属板）: 流れ方向のはぜ（継ぎ目）と、板ごとのわずかな色の差
          vec2 rd = normalize(vec2(-n.z, n.x) + 1e-5);
          float sc = dot(vPos.xz, rd) / 0.42;
          float fwS = fwidth(sc);
          float seam = 1.0 - smoothstep(0.04, 0.04 + fwS, abs(fract(sc) - 0.5) * 2.0 * 0.5);
          float vis = 1.0 - smoothstep(0.25, 0.8, fwS);
          base *= 1.0 + (hash(vec2(floor(sc), fh * 91.0)) - 0.5) * 0.10 * vis;
          base *= 1.0 - 0.28 * seam * vis;
          base *= 0.94 + 0.12 * vnoise(vPos.xz * 0.9 + fh * 30.0);
          gloss = 0.35;
        } else {
          // 陸屋根: 防水シートの継ぎ目・水のたまった跡・砂ぼこり
          vec2 q = vPos.xz;
          float big = vnoise(q * 0.22 + fh * 40.0);
          base *= 0.88 + 0.2 * big;
          base *= 1.0 - 0.10 * smoothstep(0.55, 0.8, vnoise(q * 0.07 + fh * 13.0));
          vec2 pj = q / 4.0;
          vec2 fj = abs(fract(pj) - 0.5) * 2.0;
          vec2 wj = fwidth(pj) * 2.0;
          float joint = max(1.0 - smoothstep(0.0, 0.03 + wj.x, 1.0 - fj.x), 1.0 - smoothstep(0.0, 0.03 + wj.y, 1.0 - fj.y));
          base *= 1.0 - 0.08 * step(0.4, fract(fh * 61.0)) * joint * (1.0 - smoothstep(0.2, 0.7, max(wj.x, wj.y)));
          base *= 1.0 + (vnoise(q * 9.0) - 0.5) * 0.12 * nearR;
        }
      } else {
        base *= 0.9 + 0.16 * vnoise(vPos.xz * 0.6);                      // 屋上の色むら
      }
    } else if (solid && uTint.a <= 0.0) {
      // 塔屋・パラペット・ベランダ・設備: 雨だれと色むら
      vec2 tg2 = normalize(vec2(-n.z, n.x) + 1e-5);
      float al = dot(vPos.xz, tg2);
      base *= 0.93 + 0.12 * vnoise(vec2(al * 0.8, vPos.y * 0.5) + fh * 20.0);
      base *= 1.0 - 0.07 * smoothstep(0.5, 0.9, vnoise(vec2(al * 3.0, vPos.y * 0.25)));
    }
    alb = base;
    if (lampPart) emis = spray ? base * (uSapporo ? vec3(.36,.696,.921) : vec3(.30,.38,.5)) : base * 1.7;
    if (lampPart && !spray && uLayer == 11 && dist < 14.0) {
      // 信号・街灯の LED: 近くでは粒の並びが見える
      vec2 lp = vec2(dot(vPos.xz, vec2(-n.z, n.x)), vPos.y) / 0.017;
      vec2 lc = fract(lp) - 0.5;
      float dot_ = 1.0 - smoothstep(0.30, 0.46, length(lc));
      float k = clamp(1.0 - dist / 14.0, 0.0, 1.0) * (1.0 - abs(n.y));
      base *= mix(1.0, 0.45 + 0.75 * dot_, k);
      emis = base * 1.7;
    }
    float diff = max(dot(n, uSunDir), 0.0);
    vec3 hemi = mix(uAmb * vec3(0.55, 0.52, 0.5), uAmb, n.y * 0.5 + 0.5);
    if (leaf) {
      float wrap = clamp(dot(n, uSunDir) * 0.6 + 0.4, 0.0, 1.0);          // 葉は光を通すので回り込ませる
      col = base * (hemi + uSunCol * wrap * sh);
      col += base * vec3(0.55, 0.62, 0.12) * pow(max(dot(-v, uSunDir), 0.0), 3.0) * 0.4 * sh * sunUp;
    } else if (uLayer == 4 && n.y > 0.8 && !uSapporo) {
      // 水面: さざ波で空を映す
      vec2 q = vPos.xz * 0.9 + vec2(uTime * 0.25, uTime * 0.17);
      vec2 dn = vec2(vnoise(q + vec2(0.3, 0.0)) - vnoise(q - vec2(0.3, 0.0)), vnoise(q + vec2(0.0, 0.3)) - vnoise(q - vec2(0.0, 0.3)));
      vec3 wn = normalize(vec3(dn.x * 0.5, 1.0, dn.y * 0.5));
      vec3 r = reflect(-v, wn);
      float fres = 0.04 + 0.96 * pow(1.0 - max(dot(v, wn), 0.0), 4.0);
      vec3 sky = mix(uHorizon, skyC(vec3(0.3, 0.52, 0.85)) * (1.0 - uNight) + uHorizon * uNight, clamp(r.y * 1.6, 0.0, 1.0));
      if (uShade >= 3 && uSSR > 0.5) { col = base * (hemi + uSunCol * diff * sh) * 0.75 * (1.0 - fres * 0.85); reflM = fres * 0.85; rtype = 2; }
      else col = mix(base * (hemi + uSunCol * diff * sh) * 0.75, sky, fres * 0.85);
      col += uSunCol * pow(max(dot(r, uSunDir), 0.0), 180.0) * sh * 1.6;
      alb = col * 0.5;
    } else {
      col = base * (hemi + uSunCol * diff * sh);
    }
    if (spray) col = base * (hemi * 1.15 + uSunCol * (0.5 + 0.5 * diff) * mix(0.55, 1.0, sh));     // 水しぶきは光を散らすので、日かげでも白い
    else if (lampPart) col = max(col, base * 0.9);                       // 信号・車の灯は昼も色が分かるように
    if (glass > 0.0 && uShade >= 1 && !uSapporo) {
      // 窓ガラスの映り込み: 板ごとにわずかに向きが違い、空と向かいの街並みを映す
      vec3 gn = normalize(n + (vec3(hash(gcell + 1.7), hash(gcell + 5.3), hash(gcell + 9.1)) - 0.5) * 0.07);
      vec3 r = reflect(-v, gn);
      float fres = 0.05 + 0.95 * pow(1.0 - max(dot(v, gn), 0.0), 4.0);
      vec3 env = mix(uHorizon, skyC(vec3(0.40, 0.60, 0.92)), clamp(r.y * 2.2, 0.0, 1.0));
      float az = atan(r.z, r.x) * 7.0;
      float sky = smoothstep(-0.01, 0.01, r.y - (0.03 + 0.3 * hash(vec2(floor(az), 3.0)) * clamp(1.3 - hag / 45.0, 0.15, 1.0)));
      env = mix(mix(uHorizon, vec3(0.27, 0.28, 0.30), 0.75) * (0.8 + 0.4 * hash(vec2(floor(az), 8.0))), env, sky);
      float kg = glass * (uShade >= 3 ? 0.24 + 0.72 * fres : 0.14 + 0.7 * fres) * (1.0 - uNight * 0.85);
      if (uShade >= 3 && uSSR > 0.5) { col *= 1.0 - kg; reflM = kg; rtype = 1; rnorm = gn; }      // 向かいの建物や空を映す（仕上げで足す）
      else col = mix(col, env, kg);
      if (uShade >= 3) col += glass * min(ggxSpec(gn, v, uSunDir, 0.18, 0.06), 5.0) * sh * uSunCol;       // ガラスに映る太陽
      else col += glass * pow(max(dot(r, uSunDir), 0.0), 60.0) * sh * uSunCol * 0.8;
    }
    if (gloss > 0.0 && !lampPart && uShade >= 1 && !uSapporo) {                         // 車の塗装のつや
      vec3 r = reflect(-v, n);
      float fres = pow(1.0 - max(dot(v, n), 0.0), 4.0);
      float kc = (0.05 + 0.3 * fres) * (1.0 - uNight * 0.8);
      if (uShade >= 3 && uSSR > 0.5 && uLayer == 9) { reflM = kc; rtype = 1; }
      else col += kc * mix(uHorizon, skyC(vec3(0.6, 0.72, 0.9)), clamp(r.y * 2.0, 0.0, 1.0));
      if (uShade >= 3) col += min(ggxSpec(n, v, uSunDir, uLayer == 9 ? 0.24 : 0.38, 0.06), 5.0) * sh * uSunCol * 0.8;
      else col += pow(max(dot(r, uSunDir), 0.0), 50.0) * sh * uSunCol * 0.6;
    }
    if (uSel > 0.0 && abs(vFeat - uSel) < 0.5) col = mix(col, vec3(1.0, 0.55, 0.12), 0.5);
  }
  // ---- 天気: 積雪・雨で濡れた面・曇りの色
  float refl = 0.0;                                          // 濡れた地面が映す強さ（映り込みそのものは仕上げで足す）
  bool plain = uTint.a <= 0.0 && uMode != 3;                 // ピン・看板は対象外
  bool lampP = uMode == 0 && uLayer != 5 && vCol.a > 0.9 && vCol.a < 0.998;  // 灯具・信号・水しぶき（雪をかぶせない）
  bool road = gnd > 0.5 && (gmat == 1 || gmat == 8);
  bool paved = gnd > 0.5 && (gmat == 2 || gmat == 6 || gmat == 7 || gmat == 3 || gmat == 11 || gmat == 16 || gmat == 17);
  bool waterS = gmat == 15 || (uMode == 0 && uLayer == 4);
  bool realWater = uSapporo && waterS && !lampP;
  float waterIce = .0;
  if (realWater) {
    if (uPlaneClip.y > .5) discard;
    col = waterColor(v, n, sh, dist, px, waterDx, waterDy, uLayer == 4, shoreM, rnorm, reflM, reflRough, waterIce);
    rtype = 2;
    alb = col;
  }
  bool surfL = uHasSurf.y > 0.5 && plain && uShade >= 1;
  bool surfM = uHasSurf.x > 0.5 && plain && uShade >= 3;
  float skyV = surfL ? vSky.a : 1.0;                         // 空の見える割合（焼き込み）
  bool cityMat = uSapporo && plain && !lampP && !waterS && uLayer != 13;
  vec3 localN = n;
  float localRough = .7, localSpec = .07;
  if (cityMat) {
    vec3 mat = vMat.xyz;
    if (uMode == 1) {
      if (road) mat = vec3(.72, .036, 0.);
      if (paved) mat = vec3(.57, .046, 0.);
    }
    bool leaf = uLayer == 5 && vCol.g > vCol.r * 1.06;
    bool marking = uLayer == 3 || uLayer == 8;
    vec3 ns = n;
    if (uProp > 0 && dist < 125.) ns = parkFinish(n,alb,mat,px);
    if (uLayer == 5 && !leaf && dist < 68.) {
      ns = trunk(n,px,alb);
      mat = vec3(.83,.031,.0);
    }
    if (gnd > .5 && (gmat == 4 || gmat == 13 || gmat == 14)) {
      float turf = vnoise(vPos.xz*.104 + vnoise(vPos.xz*.87));
      float dry = smoothstep(.61,.88,turf);
      alb = mix(alb,vec3(dot(alb,vec3(.25,.59,.16))),.124);
      alb *= mix(vec3(.803,.813,.946),vec3(1.067,.889,.827),dry) * (.92+.104*turf);
      alb *= mix(vec3(1.),vec3(1.29,.93,1.02),max(uSeason.y,uSeason.z));
      if (uMode == 4 && uHasShore) {
        vec2 uv = vec2((vPos.x-uMatB.x)/(uMatB.z-uMatB.x), (vPos.z+uMatB.w)/(uMatB.w-uMatB.y));
        float shore = coast(uv, vPos.xz);
        if (shore > .0) discard;
        if (shore > -1.76) alb = shoreFinish(alb,-shore,px,gbump,vPos.xz);
      }
      mat.x = .84;
    }
    if (uLayer == 1 && uWindows) {
      vec3 wallAlb = alb;
      ns = buildingFinish(n, finish, fh, px, dist, mat, wallAlb);
      alb = mix(wallAlb, alb, max(paneMask, sashMask));
    }
    if (gnd > .5 && gmat == 17 && abs(vPos.x+21.)<48. && abs(vPos.z-66.)<45.)
      plaza(vPos.xz,px,alb,gbump,mat.x,emis);
    if (gnd > .5 && shoreM > -1.21 && !road) {
      float damp = 1.-smoothstep(.025,.83,-shoreM+.13*(vnoise(vPos.xz*4.)-.5));
      mat.x = mix(mat.x,.313,damp);
      alb *= 1.-.156*damp;
    }
    bool domeSide = finish == 6 && solid && n.y < .6 && vCol.r < .48;
    if (domeSide) {
      atrium(n,v,px,alb,mat,emis,paneMask,sashMask,glassN);
      coating = .991;
    }
    if (gnd > .5 && n.y > .72) ns = normalize(n - vec3(gbump.x, .0, gbump.y) * .8);
    if (leaf) alb *= vec3(.98, 1.01, 1.11);
    vec3 bounce = surfL ? vSky.rgb : vec3(.19,.18,.16) * (1. - max(n.y, .0));
    col = cityDiffuse(alb, ns, v, sh, skyV, bounce, leaf);
    // 画面上の指定色の白線が色を失わないよう退色を抑える。
    if (marking) col = max(col, alb * .53);
    // 面全体がガラスの部分（アピアの天窓・テレビ塔の展望台・車窓）。
    float glazing = (uLayer == 1 || uLayer == 9) && !wall ?
        (1. - smoothstep(.15, .27, mat.x)) * smoothstep(.052, .065, mat.y) * (1. - mat.z) : .0;
    float clear = max(paneMask, glazing);
    if (finish == 6 && n.y > .68 && glazing > .0) {
      // 天窓のすぐ下の間接照明。ガラス枠は照明にせず、反射と光沢だけを残す。
      vec2 axis = stationAxis(vPos.xz);
      vec2 grid = abs(fract(axis+.5)-.5);
      float band = 1. - smoothstep(.03,.16+px,abs(fract(axis.x*.33+.5)-.5));
      float pass = smoothstep(.025,.094+px,min(grid.x,grid.y));
      emis += mix(vec3(.352,.52,.738),vec3(.99,.68,.32),band)*(.41+.27*band)*pass*glazing;
    }
    float clearcoat = uLayer == 9 && mat.x < .42 ? 1.0 - glazing : .0;
    float frame = sashMask * ((finish == 3 || finish == 4) ? .25 : 1.);
    mat = mix(mat, vec3(.29, .072, .51), frame);
    mat = mix(mat, vec3(.112 + .047 * (1. - coating), .065, .0), clear);
    vec3 nf = normalize(mix(ns, glassN, clear));
    vec3 vr = dot(nf, v) < .0 ? -nf : nf;
    if (wet > .15 && px < .0105 && (clear > .18 || clearcoat > .1)) {
      float bead;
      vr = raindrops(vr,vPos,px,bead);
      col += (.027+.042*max(.0,dot(vr,uSunDir)))*bead*vec3(.89,.962,1.08);
    }
    float rough = mix(mat.x, min(mat.x, .34), wet * .60);
    float nv = clamp(dot(vr,v), .0, 1.);
    float edge = pow(1. - nv, 4.);
    float metal = mat.z;
    float f0 = mix(mat.y, .48, metal);
    vec3 tint = mix(vec3(1.), alb / max(max(alb.r, max(alb.g, alb.b)), .07), metal);
    float sunSpec = min(ggxSpec(vr, v, uSunDir, max(.105,rough), f0), 12.);
    float gloss = (1. - smoothstep(.28, .72, rough));
    localN = vr;
    localRough = max(.108,rough);
    localSpec = mix(.085, .83, gloss) * (1. + .47*metal);
    float reflectivity = mix(f0 * .94, .55, edge) * gloss * (.27 + .59 * metal);
    if (clearcoat > .0) reflectivity = max(reflectivity, (.132 + .56 * edge) * clearcoat);
    float reflectionGlass = mix(.365, .553, coating) + (.49 - .18 * coating) * edge;
    reflectivity = mix(reflectivity, max(reflectionGlass, glazing * .56 + .36 * edge), clear);
    reflectivity *= (1. - (.38 + .19 * smoothstep(.04,.55,length(emis))) * uNight);
    if (reflectivity > .012 && !leaf && (gnd < .5 || glazing > .35) && !marking) {
      rnorm = vr;
      reflRough = rough;
      col *= 1. - reflectivity * mix(.76, .94, clear);
      if (uSSR > .5) { reflM = reflectivity; rtype = 1; }
      else col += dome(reflect(-v, vr)).rgb * reflectivity * tint;
    }
    vec3 spec = uSunCol * sunSpec * tint * sh * sunUp * (1. - .91 * uOvercast);
    col += spec * mix(.48, 1., gloss) * (1. - uNight);
    if (uSel > .0 && abs(vFeat - uSel) < .5) col = mix(col, vec3(1., .55, .12), .47);
  } else if (surfL && !(uSapporo && waterS)) {
    // 空からの光（日かげの明るさ）は、空が見える割合だけ届く。通りの谷間・軒下・木の下・建物の足元が暗くなる。
    // 直射日光は影の計算に任せる
    float occ = (1.0 - skyV) * (uLayer == 5 ? 0.45 : 1.0);  // 葉は光を通すので、木の中は真っ暗にはならない
    vec3 ambC = alb * uAmb * mix(0.62, 1.0, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
    col = max(col - ambC * occ * mix(0.80, 0.95, uOvercast), col * 0.2);
    // まわりの面からの照り返し: 日なたの壁や地面に当たった光が、その色を帯びて届く（赤れんがの前は赤みがかる）
    vec3 bounce = vSky.rgb * (uSunCol * sunUp * (1.0 - 0.7 * uOvercast) * 0.42 + uAmb * 0.30);
    col += alb * bounce * (1.0 - uNight);
  }
  if (uShade >= 3 && plain && !uSapporo) {
    float dayK = sunUp * (1.0 - uOvercast) * (1.0 - uNight);
    if (dayK > 0.0 && surfM) {
      // 日かげは、青空の色を帯びる（空が見えない所ほど弱い）
      vec3 skyT = uZenith / max(dot(uZenith, vec3(0.3, 0.55, 0.15)), 1e-3);
      col *= mix(vec3(1.0), mix(vec3(1.0), skyT, 0.14 * skyV), (1.0 - sh) * dayK);
    } else if (dayK > 0.0) {
      // 日かげは、青空の色を帯びる
      vec3 skyT = uZenith / max(dot(uZenith, vec3(0.3, 0.55, 0.15)), 1e-3);
      col *= mix(vec3(1.0), mix(vec3(1.0), skyT, 0.14), (1.0 - sh) * dayK);
      // 日なたの地面からの照り返しで、壁の下のほうがほんのり明るい
      if (gnd < 0.5) col += alb * uSunCol * vec3(0.50, 0.46, 0.40) * 0.13 * dayK * clamp(0.8 - n.y, 0.0, 1.0) * exp(-max(hag, 0.0) / 45.0);
      // 太陽の照り返し: 面のなめらかさで、強さと広がりが変わる
      float rough = 0.0, f0 = 0.04, sk = 0.0;
      if (gnd > 0.5) { if (road) { rough = 0.50; sk = 0.45; } else if (paved) { rough = 0.55; sk = 0.30; } }
      else if (uMode == 2 || (uMode == 0 && uLayer == 1)) { rough = n.y > 0.5 ? 0.45 : 0.62; sk = n.y > 0.5 ? 0.35 : 0.18; }
      else if (uMode == 0 && (uLayer == 11 || uLayer == 6)) { rough = 0.42; sk = 0.35; f0 = 0.08; }
      if (sk > 0.0) col += uSunCol * min(ggxSpec(n, v, uSunDir, rough, f0), 4.0) * sk * sh * dayK;
    }
  }
  float snowAmt = 0.0;
  if (uSnow > 0.0 && plain && !lampP) {
    float big = vnoise(vPos.xz * 0.07 + 2.0), mid = vnoise(vPos.xz * 0.9 + 3.0);
    float sQ = uSnowOpt.x;                                   // 雪の量（0.6 少なめ・1 ふつう・1.4 多め）
    int sRoad = int(uSnowOpt.y + 0.5);                       // 車道: 0 = 圧雪, 1 = まだら, 2 = 除雪済み
    float cov;
    if (gnd > 0.5) {
      if (road) {
        float rn = vnoise(vPos.xz * 0.16 + 7.0) * 0.6 + vnoise(vPos.xz * 0.55 + 1.0) * 0.4;
        if (sRoad == 0) cov = 1.0;                                                // 圧雪: 一面が白い
        else if (sRoad == 1) cov = 1.0 - 0.4 * smoothstep(0.50, 0.85, rn);        // まだら: ところどころ路面がうっすらのぞく
        else cov = 0.55 * smoothstep(0.50, 0.74, rn) * smoothstep(0.35, 0.6, vnoise(vPos.xz * 0.05 + 9.0) + (sQ - 1.0) * 0.5);   // 除雪済み: 黒い路面に、雪が少し残る
      }
      else if (waterS) cov = smoothstep(0.40, 0.58, big * 0.75 + mid * 0.25) * uSnowOpt2.z;                  // 水面: 氷に雪。流れのある所は開いている
      else if (paved && uSnowOpt.z > 0.5) cov = 0.22 + 0.6 * smoothstep(0.42, 0.72, vnoise(vPos.xz * 0.28 + 4.0) * 0.6 + mid * 0.4 + (sQ - 1.0) * 0.3);   // 除雪した歩道: 踏み跡に雪が残る
      else cov = 1.0;
      if (sQ < 0.9 && !road && !waterS) cov *= smoothstep(0.30, 0.55, big * 0.45 + mid * 0.55 + 0.12);       // 少なめ: 地面がところどころのぞく
    } else if (uLayer == 4) {
      cov = smoothstep(0.40, 0.58, big * 0.75 + mid * 0.25) * step(0.8, n.y) * uSnowOpt2.z;
    } else if (uLayer == 5) {
      cov = smoothstep(0.1, 0.65, n.y) * clamp(0.5 + 0.5 * noise3(vPos * 1.7) + (sQ - 1.0) * 0.7, 0.0, 1.0) * uSnowOpt2.y;   // 木: 枝や葉の上に積もる
    } else if (uLayer == 9) {
      cov = smoothstep(0.75, 0.95, n.y) * smoothstep(0.42, 0.6, vnoise(vPos.xz * 0.3 + 11.0) + (sQ - 1.0) * 0.4);   // 車: 停めてあった車の屋根だけ
    } else if (uLayer == 13) {
      cov = 1.0;                                                                                              // 除雪の雪山
    } else {
      cov = smoothstep(0.45 - (sQ - 1.0) * 0.3, 0.8 - (sQ - 1.0) * 0.3, n.y);                                 // 屋根・屋上・塀の上など、上を向いた面
      if (uLayer == 1 || uMode == 2) cov *= uSnowOpt2.x;
    }
    if (realWater) {
      vec2 wnd = mat2(.86,.51,-.51,.86)*vPos.xz;
      float drift = vnoise(wnd*vec2(.19,.75))*.67 + vnoise(wnd*vec2(.73,4.7))*.33;
      float lay = mix(big,drift,.31)*.76 + mid*.24;
      cov = smoothstep(.465,.687,lay + .19*(sQ-1.)) * waterIce;
      // 凍って噴流を止めた水盤には、池より厚く雪がたまる。
      if (uLayer==4) cov=max(cov,waterIce*smoothstep(.244,.527,lay+.06+.14*(sQ-1.)));
    }
    snowAmt = clamp(cov, 0.0, 1.0) * smoothstep(0.0, 1.0, uSnow);
    if (!waterS) snowAmt *= mix(.07,1.,exposed);
    if (snowAmt > 0.0) {
      float pkd = road ? 1.0 : paved ? 0.4 : 0.0;                                                          // 踏み固められた雪は灰色がかる
      vec3 sAlb = mix(vec3(0.94, 0.95, 0.97), vec3(0.76, 0.755, 0.75) * (0.92 + 0.16 * mid), pkd);
      if (road) sAlb = mix(sAlb, sAlb * vec3(0.90, 0.86, 0.80), smoothstep(0.45, 0.8, vnoise(vPos.xz * 0.35 + 21.0)) * 0.6);   // 砂や泥のまじった所
      vec3 bankG = vec3(0.0);
      if (uLayer == 13) {                                                                                     // 雪山: 道路側のすそは泥まじり。表面はでこぼこ
        sAlb = vCol.rgb * (0.90 + 0.14 * noise3(vPos * 1.9)) * (0.93 + 0.10 * noise3(vPos * 7.0));
        vec3 q3 = vPos * 2.6;
        bankG = vec3(noise3(q3 + vec3(0.3, 0.0, 0.0)) - noise3(q3 - vec3(0.3, 0.0, 0.0)), noise3(q3 + vec3(0.0, 0.3, 0.0)) - noise3(q3 - vec3(0.0, 0.3, 0.0)),
                     noise3(q3 + vec3(0.0, 0.0, 0.3)) - noise3(q3 - vec3(0.0, 0.0, 0.3)));
      }
      sAlb *= 0.95 + 0.07 * big;
      vec3 sn = n;
      float nearS = clamp(1.0 - dist / 110.0, 0.0, 1.0);
      if (n.y > 0.7 && nearS > 0.0) {                                                                         // 雪面のなだらかな起伏
        vec2 sp = vPos.xz * 1.2;
        vec2 g2 = vec2(vnoise(sp + vec2(0.35, 0.0)) - vnoise(sp - vec2(0.35, 0.0)), vnoise(sp + vec2(0.0, 0.35)) - vnoise(sp - vec2(0.0, 0.35)));
        sn = normalize(n + vec3(-g2.x, 0.0, -g2.y) * 0.55 * nearS * (road ? 0.0 : 1.0 - pkd * 0.6));
      }
      if (uLayer == 13) {
        sn = normalize(n - bankG * 0.9 * clamp(1.0 - dist / 160.0, 0.0, 1.0));
      }
      vec3 skyL = uAmb * mix(vec3(0.94, 1.0, 1.10), vec3(1.16, 1.15, 1.13), uOvercast) * (0.8 + 0.4 * clamp(sn.y, 0.0, 1.0));   // 晴れた日の影の中の雪は、空の色で青みがかる
      vec3 sLit = sAlb * (skyL + uSunCol * max(dot(sn, uSunDir), 0.0) * sh * 0.62);
      if (uSapporo) {
        // 雪面だけが白く飛ばないように、空からの拡散光と直射を別々の強度で合成。
        float sun = max(dot(sn,uSunDir),.0)*sh;
        vec3 blue = skyL * mix(vec3(.858,.90,.94),vec3(.88),uOvercast);
        sLit = sAlb*sqrt(blue*blue+uSunCol*uSunCol*sun*.684);
        sLit *= (.953+.041*mid+.043*big)*(.88+.12*skyV);
        if (realWater) sLit *= vec3(.916,.955,.985);
      }
      if (dist < 45.0 && n.y > 0.7) {                                                                         // 雪のきらめき
        float spk = step(0.9968, hash(floor(vPos.xz * 150.0)));
        sLit += spk * uSunCol * sh * sunUp * (1.0 - uOvercast) * pow(max(dot(reflect(-v, sn), uSunDir), 0.0), 5.0) * 1.4;
      }
      col = mix(col, sLit, snowAmt);
      alb = mix(alb, sAlb, snowAmt);
      if (road) refl = 0.10 * uSnow * exposed * (0.4 + 0.6 * snowAmt) * pow(1.0 - max(dot(v, n), 0.0), 4.0);           // 凍った路面のかすかな照り
    }
    if (road && sRoad == 2) {                                                                                 // 除雪済みの車道: 解けた水で濡れて黒い
      float wk = uSnow * exposed * (1.0 - snowAmt);
      col *= mix(1.0, 0.66, wk);
      alb *= mix(1.0, 0.66, wk);
      refl = max(refl, 0.55 * wk * mix(0.42, 1.0, puddle(vPos.xz)) * (0.045 + 0.955 * pow(1.0 - max(dot(v, n), 0.0), 3.6)));
    }
  }
  if (uWet > 0.0 && plain) {
    float wetK = wet * (1.0 - snowAmt);
    float dk = 0.85;                                                                                          // 濡れると色が濃くなる（しみ込む材質ほど暗い）
    if (gnd > 0.5) dk = (road || gmat == 17) ? 0.56 : (gmat == 4 || gmat == 14) ? 0.90 : waterS ? 1.0 : 0.68;
    else if (uLayer == 1 || uMode == 2) dk = mix(0.92, 0.78, smoothstep(0.3, 0.8, n.y));
    else if (uLayer == 5) dk = 0.86;
    else if (uLayer == 9 || lampP) dk = 1.0;
    col *= mix(1.0, dk, wetK);
    alb *= mix(1.0, dk, wetK);
    if (gnd > 0.5 && n.y > 0.9 && !waterS && gmat != 4 && gmat != 14) {
      float pud = puddle(vPos.xz) * ((road || paved || gmat == 0) ? 1.0 : 0.5);                               // 水たまり
      if (surfM) pud *= clamp(vMat.a * 1.25, 0.0, 1.0);
      float fr = 0.045 + 0.955 * pow(1.0 - max(dot(v, n), 0.0), 3.6);
      float frP = mix(fr, 0.30 + 0.70 * fr, pud);                  // 水たまりの水面は鏡のよう（路面の色が消え、映り込みが主になる）
      float strength = (road || paved) ? 1.0 : gmat == 0 ? 0.7 : 0.35;
      if (uSapporo && (uLayer == 3 || uLayer == 8)) strength = .82;
      refl = max(refl, wetK * strength * mix(0.42 * fr, frP, pud));
      col *= 1.0 - 0.55 * pud * wetK;
      if (uShade >= 3) col += uSunCol * min(ggxSpec(n, v, uSunDir, mix(0.32, 0.12, pud), 0.04), 6.0) * wetK * sh * sunUp * (1.0 - uOvercast) * (1.0 - uNight);
      alb *= 1.0 - 0.55 * pud * wetK;
    } else if (uLayer == 9 || (uLayer == 1 && n.y > 0.5)) {
      col += wetK * 0.10 * uHorizon * pow(1.0 - max(dot(v, n), 0.0), 3.0);                                    // 濡れた屋根・車のつや
    }
  }
  if (surfM && !lampP && !uSapporo) {
    // ---- 地図の材質（v1.2 SURF）による光の反射: 太陽の照り返し・空の映り込み・雨に濡れたつや
    float wetA = uWet * (1.0 - snowAmt);
    float rough = vMat.r, f0 = vMat.g, metal = vMat.b, holds = vMat.a;
    float pudW = holds * puddle(vPos.xz);
    rough = mix(rough, mix(0.30, 0.07, pudW), wetA * mix(0.55, 1.0, holds));         // 濡れると表面に水の膜ができて、つやが出る
    f0 = mix(f0, max(f0, 0.02 + 0.02 * pudW), wetA);
    vec3 tint = mix(vec3(1.0), alb / max(max(alb.r, max(alb.g, alb.b)), 0.05), metal);  // 金属は自分の色で光を返す
    float fm = mix(f0, max(f0, 0.55), metal);
    float NoV = max(dot(n, v), 1e-3);
    float fres = fm + (1.0 - fm) * pow(1.0 - NoV, 5.0) * (1.0 - rough) * (1.0 - rough);
    float dayK = sunUp * (1.0 - uNight);
    // 太陽の照り返し（面のなめらかさで、鋭い光の点にも、広いぼんやりした光にもなる）。視線と太陽の位置で変わる
    float spec = min(ggxSpec(n, v, uSunDir, max(rough, 0.05), fm), 12.0);
    col += uSunCol * tint * spec * sh * dayK * (1.0 - 0.85 * uOvercast) * mix(0.6, 1.0, skyV);
    // 空の映り込み（反射の向きの空の色。まわりに遮られている所は弱い）
    vec3 r = reflect(-v, n);
    vec3 env = r.y > 0.0 ? skyReal(r) : uHorizon * 0.55;
    env = mix(env * 0.35, env, skyV);
    float kE = fres * (1.0 - snowAmt);
    float glassM = smoothstep(0.05, 0.065, vMat.g) * (1.0 - smoothstep(0.18, 0.32, vMat.r)) * (1.0 - metal);   // ガラスの面
    if (uSSR > 0.5 && rough < 0.32 && gnd < 0.5 && reflM <= 0.0) {
      reflM = max(kE * (1.0 - rough / 0.32), glassM * (0.30 + 0.70 * pow(1.0 - NoV, 3.0)) * (1.0 - uNight * 0.85));
      rtype = 1; col *= 1.0 - reflM * (0.5 + 0.25 * glassM);                            // なめらかな面は、向かいの街並みも映す（仕上げで足す）
    } else if (reflM <= 0.0) {
      col += env * tint * kE * (1.0 - rough * 0.6) * (1.0 - uNight * 0.85) * 0.5;
    }
    // 雨: 上を向いた面（陸屋根・ベンチ・水盤のふち）にも水がたまって映り込む
    if (wetA > 0.0 && gnd < 0.5 && n.y > 0.85 && holds > 0.05) {
      float fr2 = 0.045 + 0.955 * pow(1.0 - NoV, 3.6);
      refl = max(refl, wetA * holds * mix(0.4 * fr2, 0.30 + 0.70 * fr2, pudW));
      col *= 1.0 - 0.45 * pudW * wetA;
    }
  }
  if (cityMat && gnd < .5 && n.y > .85 && vMat.a > .05 && uWet > .0) {
    float wetA = wet * (1. - snowAmt);
    float pudW = vMat.a * puddle(vPos.xz);
    float fr = .045 + .955 * pow(1. - clamp(dot(n,v),.0,1.), 3.6);
    refl = max(refl, wetA * vMat.a * mix(.4 * fr, .30 + .7 * fr, pudW));
    col *= 1. - .45 * pudW * wetA;
  }
  reflM *= 1.0 - snowAmt;
  if (reflM > refl) refl = reflM; else rtype = 0;
  if (uOvercast > 0.0) col = mix(col, vec3(dot(col, vec3(0.3, 0.55, 0.15))), 0.14 * uOvercast);
  col *= uGrade;
  if (uNight > 0.0) {
    // 夜: 月明かり ＋ 街全体のぼんやりした明るさ ＋ 街灯・店先の光（ライトマップ）＋ 自ら光るもの
    vec3 lamp = lm.rgb * lm.rgb * 2.0 * inb;
    lamp *= exp(-max(hag, 0.0) / 7.0) * (n.y > 0.5 ? 1.0 : 0.8);
    lamp = lamp * 1.1 / (1.0 + lamp * 0.85);                 // 強い光は頭打ちにして白飛びを防ぐ
    if (uLayer == 11) lamp *= 0.35;                          // 街灯・信号機の柱は自分の灯に照らされない
    vec3 area = textureLod(uLightMap, luv, 5.0).rgb;         // まわり数十 m の平均の明るさ（街の照り返し）
    area = area * area * inb;
    vec3 moon = vec3(0.045, 0.052, 0.085) * (0.55 + 0.45 * max(n.y, 0.0)) + vec3(0.03, 0.035, 0.05) * sh * max(dot(n, uSunDir), 0.0);
    vec3 city = vec3(0.03, 0.026, 0.022) + area * 0.6 * exp(-max(hag, 0.0) / 60.0);
    vec3 nightCol = alb * ((moon + city) * mix(0.25, 1.0, skyV) + lamp) + emis;
    if (cityMat || realWater) {
      bool leaf = uLayer == 5 && vCol.g > vCol.r * 1.06;
      bool hard = gnd > .5 || uLayer == 3 || uLayer == 8 || (uProp == 3 && n.y > .8);
      float damp = hard ? wet * (1. - snowAmt) : .0;
      float fade = (1. - smoothstep(194., 490., dist)) * step(1.,uLampMap.z);
      if (realWater) {
        localN = rnorm;
        localRough = max(.171,reflRough+.055);
        localSpec = mix(.84,.46,waterIce)*(1.-.92*snowAmt);
      } else if (hard) {
        float pool = damp > .0 ? puddle(vPos.xz) : .0;
        vec2 film = vec2(vnoise(vPos.xz*13.),vnoise(vPos.xz*14.-13.))-.5;
        film *= .081*(1.-.72*pool)*(1.-smoothstep(.018,.11,px));
        if (uRain > .0 && dist < 38.) film += rainWaves(vPos.xz,uTime,px)*.091*uRain*pool;
        localN = normalize(mix(localN,n,.53*damp) + vec3(film.x,.0,film.y)*damp);
        localRough = mix(.551-.09*snowAmt,.376-.216*pool,damp);
        localSpec = mix(.041+.13*snowAmt,.77+.26*pool,damp);
      }
      // 拡散光はエネルギーとして加算し、鏡面のハイライトは光源の色を保つ。
      vec3 energy, glint;
      localLights(vPos,localN,v,dist,localRough,localSpec,px,leaf ? .88 : .0,energy,glint);
      if (realWater) {
        nightCol = col + lamp*.048 + vec3(.052,.106,.138)*sqrt(energy);
        if (waterIce>.0) {
          vec3 frost = mix(vec3(.24,.46,.57),vec3(.876,.906,.978),snowAmt);
          vec3 reflected = vec3(.093,.113,.166)+.23*area+lamp*.23;
          nightCol = mix(nightCol,max(nightCol,frost*sqrt(energy+reflected*reflected)),waterIce);
        }
      } else {
        vec3 city = cityNight(alb, n, skyV, sh, hag, hb, finish, lamp*(1.-.67*fade), area, vec3(.0));
        vec3 lit = sqrt(max(vec3(.0), city*city + alb*alb*energy));
        nightCol = lit * (1. - .29*damp) + emis;
      }
      nightCol += glint * inversesqrt(glint+.077) * (realWater ? .63 : .50);
    }
    col = mix(col, nightCol, uNight);
  }
  if (cityMat && (uProp==3 || uProp==1) && dist < 99. && n.y < .72 && uWaterLevel.y>.5)
    col=lightFromWater(col,alb,n,dist,px);
  if (uSapporo && uUnderCount>0 && dist < 34. && !waterS &&
        (gnd>.5 || uLayer==3 || uLayer==8 || uLayer==12)) {
    float contact = vehicleContact(vPos)*(1.-smoothstep(22.,32.,dist));
    col *= 1.-contact*.86;
    refl *= 1.-contact*.94;
  }
  // 上空では地表付近の濃い靄を通る割合が小さい。高度に対して指数減衰する密度の積分。
  float airPath = dist;
  if (uSapporo && uCam.y > 120.) {
    float h = max(.001,(uCam.y-120.)*.00110);
    airPath *= mix((1.-exp(-h))/h,1.,.66*uOvercast);
  }
  float fog = (1.0 - exp(-pow(airPath * uFog, 2.0))) * (1.0 - 0.45 * uNight);   // 夜は遠くの明かりまで見通せる
  if (refl > 0.0 && uSSR < 0.5) {                // 仕上げが使えないとき: 空の色だけを映す
    vec3 rr = reflect(-v, n);
    col += refl * mix(uHorizon, uZenith, pow(clamp(rr.y, 0.0, 1.0), 0.55));
  }
  refl *= 1.0 - fog;
  vec3 fogC = uHorizon;
  if (uShade >= 3) {                             // 空気の層: 遠くは青みがかってかすみ、太陽の方角は明るい
    float glare = pow(max(dot(-v, uSunDir), 0.0), 6.0) * (1.0 - uOvercast) * clamp(1.0 - 2.0 * uNight, 0.0, 1.0);
    fogC = uHorizon + uSunCol * 0.22 * glare;
    float haze = (1.0 - exp(-dist * 0.00011)) * 0.5 * (1.0 - 0.7 * uNight);
    if (uSapporo) {
      haze = (1. - exp(-airPath * .00040)) * .47 * (1. - .74 * uNight);
      // 雪中の街明かりは細かな氷粒で散乱し、通りの奥から低い雲までつながる。
      float soft=(1.-exp(-.00158*airPath))*uFall;
      haze=mix(haze,.78,soft);
      fogC+=vec3(.079,.085,.122)*uNight*soft;
    }
    col = mix(col, mix(uHorizon, uZenith, 0.3) + uSunCol * 0.10 * glare, haze);
    refl *= 1.0 - haze;
  }
  vec3 outc = mix(col, fogC, fog);
  if (uSapporo && (uLayer == 7 || uLayer == 1)) {
    // 外周の山腹に林の濃淡をつける。遠景に重なる境界も、手前の尾根と建物は残す。
    float side = max(abs(vPos.x),abs(vPos.z));
    float height = uLayer == 1 ? vPos.y-hb : vPos.y;
    float woods = smoothstep(2280.,2900.,side) * smoothstep(18.,78.,height);
    if (woods > .0) {
      float crown = .32*vnoise(vPos.xz*.017) + .42*vnoise(vPos.xz*.048) + .26*vnoise(vPos.xz*.143);
      float lighting = max(.0,dot(uSunDir,n))*(1.-uOvercast);
      vec3 leaf = mix(vec3(.067,.118,.091), vec3(.133,.224,.169),crown);
      float frost = uSnow*smoothstep(.42,.91,n.y+.13*crown);
      leaf = mix(leaf,vec3(.664,.731,.825),frost*(.56+.42*crown));
      leaf *= vec3(.67,.74,.894)+1.10*lighting*uSunCol;
      leaf = mix(leaf,vec3(.031,.042,.062) + uSnow*.039, uNight);
      float hr = 1.-exp(-(.00007+.00024*uOvercast)*dist-.15);
      float glow = pow(max(.0,dot(-v,uSunDir)),5.)*(1.-uOvercast);
      vec3 land = mix(leaf,mix(uHorizon,uZenith,.40)+.17*uSunCol*glow,hr);
      float across = smoothstep(3460.,4250.,side) * (1.-smoothstep(680.,1550.,uCam.y));
      land = mix(land,dome(-v).rgb,.37*across);
      if (uLayer == 1) woods *= (.23+.39*smoothstep(2350.,4200.,dist))*(1.-.69*uNight);
      outc = mix(outc,land,woods);
    }
  }
  if (uTownFade != 0) {
    // 郊外の建物は最後の数街区で遠景へ引き継ぐ。地上近くの物は残す。
    float side = max(abs(vPos.x),abs(vPos.z));
    float exterior = smoothstep(3530.,4285.,side)*smoothstep(490.,1140.,dist);
    if (uTownFade == 2) {
      // 望遠では地形用の低解像度の空を混ぜず、背後に既に描いた高精細な遠景を見せる。
      float fade = max(exterior,uDraw>.0 ? smoothstep(uDraw-uDrawW,uDraw,dd) : .0);
      if (fade > .0) {
        float choice = uLayer == 1 && fid > .5 ? fh : fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
        if (choice <= fade) discard;
      }
    } else if (exterior > .0) {
      outc = mix(outc,dome(-v).rgb,exterior);
      refl *= 1.-exterior;
    }
  }
  if (uDraw > 0.0 && uTownFade != 2) {          // 描画距離の端は、その向きの空の色へなじませる
    vec3 sd = -v;
    vec3 sky = sd.y < 0.0 ? uHorizon * mix(1.0, 0.93, smoothstep(0.0, 0.05, -sd.y))
                          : mix(uHorizon, uZenith, pow(clamp(sd.y, 0.0, 1.0), 0.55));
    if (uShade >= 3) sky = skyReal(sd);
    sky += vec3(0.11, 0.065, 0.035) * uNight * exp(-max(sd.y, 0.0) * 9.0);
    if (uSapporo && dd >= uDraw-uDrawW) sky = dome(sd).rgb;
    outc = mix(outc, sky, smoothstep(uDraw - uDrawW, uDraw, dd));
    refl *= 1.0 - smoothstep(uDraw - uDrawW, uDraw, dd);
  }
  outColor = vec4(outc, uSSR > 0.5 ? (refl > 0.0 ? refl + 2.0 * float(rtype) : 0.0) : 1.0);
  outNrm = vec4(rnorm, 1.0);
  if (uSapporo && uSSR > .5) {
    // 反射率で重み付けすれば、MSAA で窓と壁が混ざった画素でも種類・法線を復元できる。
    outColor.a = clamp(refl, .0, 1.);
    if (rtype==0 && refl>.0) reflRough = .43-.30*puddle(vPos.xz);
    outNrm = vec4(rnorm, float(rtype) + reflRough * .8) * outColor.a;
  }
}"""

depthVS = """#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aCol;
layout(location=3) in vec2 aUv;
uniform mat4 uLightVP;
uniform int uTreeDepth;
""" + vehicles.VERTEX + """
void main() {
  vec4 q = uLightVP * vec4(uCarMode > 0 ? vehiclePosition(aPos) : aPos,1.);
  if (uCarMode < 0 && nearby(aUv)) q = vec4(2.,2.,2.,1.);
  if (uTreeDepth > 0 && aCol.g > aCol.r * 1.06 &&
      (uTreeDepth == 1 || aCol.b < aCol.r*1.1)) q = vec4(2.,2.,2.,1.);
  gl_Position = q;
}"""

depthFS = """#version 330 core
out vec4 o;
void main() { o = vec4(1.0); }"""

glowVS = """#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aCol;
layout(location=2) in vec2 aSB;      // 大きさ（m）, 点滅
uniform mat4 uVP; uniform float uPx, uTime, uNight;
uniform vec3 uDrawC; uniform float uDraw, uDrawW;   // 描画距離（0 = 無制限）
uniform bool uSapporo;
uniform vec4 uGlowClip;
uniform vec3 uEye;
uniform ivec3 uGlowLayers;
uniform float uHaze;
out vec3 vC; out float vA;
out float vHalo;
void main() {
  vec4 c = uVP * vec4(aPos, 1.0);
  vHalo = 0.;
  bool hidden = false;
  if (uSapporo) {
    // 深度を灯具表面のすぐ手前に置く。壁の後ろの灯は隠したままにする。
    vec3 v = uEye - aPos;
    float size = aSB.x;
    float offset = size < .65 ? .135 : .255;
    c = uVP * vec4(aPos + v * offset / max(.75,length(v)), 1.);
    vHalo = .42 + .58 * smoothstep(.37,1.3,size);
    bool spray = size > 2. && aCol.b > .99 && aCol.r < .85;
    bool car = abs(size-.55)<.004 || abs(size-.4)<.004;
    hidden = (car && uGlowLayers.x == 0) || (spray && uGlowLayers.y == 0)
           || (aCol.g < .63 && size > 2.1 && aSB.y < .5 && uGlowLayers.z == 0)
           || (uGlowClip.y > .5 && dot(uGlowClip, vec4(aPos,1.)) < .018);
    if (spray) vHalo = .125;
  }
  gl_Position = c;
  float px = aSB.x * uPx / max(c.w, 0.5) * 1.7;            // にじみを含めた直径（画素）
  gl_PointSize = clamp(px, 2.5, 110.0);
  float blink = aSB.y > 0.5 ? smoothstep(0.35, 0.5, abs(fract(uTime * 0.55 + aPos.x * 0.017) - 0.5) * 2.0) : 1.0;
  vA = uNight * blink * clamp(px / 2.5, 0.25, 1.0) * (1.0 - smoothstep(1500.0, 3500.0, c.w));
  if (uDraw > 0.0) vA *= 1.0 - smoothstep(uDraw - uDrawW, uDraw, length(aPos - uDrawC));
  vC = aCol;
  if (uSapporo) {
    if (hidden || vA <= .0001) gl_Position = vec4(2.,2.,2.,1.);
    gl_PointSize = clamp(px*(1.94+.95*uHaze), 3.4, 182.);
    vA *= mix(.68, 1., smoothstep(.6, 3.5, px));
    vC = pow(max(aCol,vec3(.0)),vec3(1.42));
  }
}"""

glowFS = """#version 330 core
in vec3 vC; in float vA;
in float vHalo;
uniform bool uSapporo;
uniform float uHaze;
uniform vec4 uGlowClip;
out vec4 o;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(q, q);
  if (r2 > 1.0) discard;
  if (uSapporo) {
    float r = sqrt(r2);
    float hot = exp(-r2*211.);
    float veil = (exp(-r*5.)-.006738) * (.49+.312*uHaze);
    if (uGlowClip.y > .5) {
      // 鏡像は縮小と波面で平均される前の光束。主画面のフレアは映さない。
      vec3 flux = vC * (34.*exp(-r2*53.) + 2.4*veil);
      o = vec4(flux*vA*vHalo,1.);
      return;
    }
    float flare = exp(-abs(q.y)*89.) * exp(-abs(q.x)*3.12) * (.22+.09*uHaze);
    float streak = exp(-abs(abs(q.x)-abs(q.y))*65.) * exp(-r*5.) * .22;
    float rim = 1.-smoothstep(.78,1.,r);
    vec3 light = vC*(hot*1.86 + veil + (flare+streak)*rim) + vec3(hot*.152);
    o = vec4(light*vA*vHalo,1.);
    return;
  }
  float core = exp(-r2 * 22.0), halo = exp(-r2 * 6.0) * 0.16 + (1.0 - r2) * 0.02;
  o = vec4((vC * (core * 1.4 + halo) + vec3(core * 0.6)) * vA, 1.0);
}"""

skyVS = """#version 330 core
out vec2 vNdc;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
  vNdc = p; gl_Position = vec4(p, 0.9999, 1.0);
}"""

skyFS = """#version 330 core
in vec2 vNdc;
uniform mat4 uInvVP; uniform vec3 uCam, uSunDir, uZenith, uHorizon, uSunCol;
uniform float uNight, uTime;
uniform float uOvercast;      // 1 = 雨や雪の曇り空
uniform float uAlpha;         // 書き出す α（仕上げを通すときは 0 = 映り込みなし）
uniform int uShade;           // シェーダー（3 以上 = 大気の散乱をまねた空・太陽の円盤）
layout(location=0) out vec4 o;
layout(location=1) out vec4 oNrm;
//@SKY
float h3(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
float h2(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float n2(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) { return n2(p) * 0.5 + n2(p * 2.03 + 11.0) * 0.25 + n2(p * 4.1 + 23.0) * 0.125 + n2(p * 8.3 + 5.0) * 0.0625; }
void main() {
  vec4 w = uInvVP * vec4(vNdc, 1.0, 1.0);
  vec3 d = normalize(w.xyz / w.w - uCam);
  vec3 col = mix(uHorizon, uZenith, pow(clamp(d.y, 0.0, 1.0), 0.55));
  if (d.y < 0.0) col = uHorizon * mix(1.0, 0.93, smoothstep(0.0, 0.05, -d.y));   // 地平線の下（境目に線が出ないよう、なだらかに）
  if (uShade >= 3) col = skyReal(d);
  float s = max(dot(d, uSunDir), 0.0);
  if (uShade < 3) col += uSunCol * (pow(s, 900.0) * 3.0 + pow(s, 10.0) * 0.12) * (1.0 - uOvercast);
  else {                                                     // 太陽（まぶしい円盤）と月
    float mu = dot(d, uSunDir);
    col += uSunCol * smoothstep(0.99980, 0.99993, mu) * 16.0 * (1.0 - uOvercast) * clamp(1.0 - 2.0 * uNight, 0.0, 1.0);
    float mk = smoothstep(0.99972, 0.99982, mu) * clamp(2.0 * uNight - 1.0, 0.0, 1.0) * (1.0 - uOvercast);
    col = mix(col, vec3(0.93, 0.94, 1.0) * (1.25 - 0.3 * n2(d.xy * 260.0)), mk);
  }
  if (uNight > 0.0) col += vec3(0.11, 0.065, 0.035) * uNight * exp(-max(d.y, 0.0) * 9.0);   // 街明かりで地平線がぼんやり明るい
  float cloud = 0.0;
  if (d.y > 0.015) {                                         // うすい雲（高さ一定の面に投影）
    vec2 cp = d.xz / (d.y + 0.12) * 1.3 + vec2(uTime * 0.004, uTime * 0.0015);
    cloud = smoothstep(0.5, 0.78, fbm(cp)) * smoothstep(0.015, 0.14, d.y) * 0.75;
    vec3 lit = mix(vec3(1.0), uSunCol * 1.08, 0.5) * (0.82 + 0.18 * max(dot(d, uSunDir), 0.0));
    if (uShade >= 3) {                                       // 雲の立体感: 太陽の側が明るく、厚い所と反対側は陰る
      float f1 = fbm(cp), f2 = fbm(cp + normalize(uSunDir.xz + 1e-4) * 0.10);
      float thick = clamp((f1 - 0.5) / 0.28, 0.0, 1.0);
      float side = clamp(0.5 + (f1 - f2) * 3.5, 0.0, 1.0);
      lit *= mix(0.64, 1.12, side) * mix(1.0, 0.84, thick * thick);
      lit += uSunCol * 0.6 * pow(max(dot(d, uSunDir), 0.0), 10.0) * (1.0 - thick);     // 太陽の近くの薄い雲は輝く
      lit = mix(lit, lit * vec3(0.82, 0.88, 1.0), 0.3 * (1.0 - side));
    }
    vec3 cc = mix(lit, vec3(0.13, 0.095, 0.075), uNight);   // 夜は街明かりに照らされた暗い橙色
    col = mix(col, cc, cloud * mix(1.0, 0.55, uNight));
  }
  if (uOvercast > 0.0 && d.y > 0.0) {                       // 一面の厚い雲（むらがゆっくり流れる）
    vec2 cq = d.xz / (d.y + 0.22) * 0.8 + vec2(uTime * 0.006, uTime * 0.0025);
    vec3 oc = uZenith * mix(0.80, 1.16, smoothstep(0.3, 0.75, fbm(cq)));
    oc = mix(uHorizon, oc, smoothstep(0.0, 0.22, d.y));
    oc += vec3(0.11, 0.065, 0.035) * uNight * exp(-d.y * 5.0);
    col = mix(col, oc, uOvercast);
    cloud = max(cloud, uOvercast);
  }
  if (uNight > 0.0 && d.y > 0.02) {   // 星
    vec3 q = floor(d * 380.0);
    float st = step(0.9975, h3(q)) * (0.4 + 0.6 * h3(q + 7.0)) * smoothstep(0.02, 0.25, d.y);
    col += vec3(st) * uNight * (1.0 - cloud) * 0.8;
  }
  o = vec4(col, uAlpha);
  oNrm = vec4(0.);
}"""


# ---------------------------------------------------------------- 仕上げ（光のにじみ・色の調整）
postVS = """#version 330 core
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}"""

# 縮小: 明るい部分だけを取り出しながら半分の大きさへ（uThreshold < 0 なら取り出さずに縮小だけ）
downFS = """#version 330 core
in vec2 vUv;
uniform sampler2D uSrc; uniform vec2 uTexel; uniform float uThreshold;
out vec4 o;
vec3 pick(vec2 uv) {
  vec3 c = min(texture(uSrc, uv).rgb, vec3(8.0));
  if (uThreshold >= 0.0) {
    float l = max(c.r, max(c.g, c.b));
    c *= max(l - uThreshold, 0.0) / max(l, 1e-4);
  }
  return c;
}
void main() {
  vec3 c = pick(vUv) * 4.0;
  c += pick(vUv + uTexel * vec2(-1.0, -1.0)) + pick(vUv + uTexel * vec2(1.0, -1.0));
  c += pick(vUv + uTexel * vec2(-1.0, 1.0)) + pick(vUv + uTexel * vec2(1.0, 1.0));
  o = vec4(c / 8.0, 1.0);
}"""

# 拡大: 小さい画像をなめらかに広げて足し込む
upFS = """#version 330 core
in vec2 vUv;
uniform sampler2D uSrc; uniform vec2 uTexel; uniform float uGain;
out vec4 o;
void main() {
  vec3 c = texture(uSrc, vUv + uTexel * vec2(-1.0, 0.0)).rgb + texture(uSrc, vUv + uTexel * vec2(1.0, 0.0)).rgb;
  c += texture(uSrc, vUv + uTexel * vec2(0.0, -1.0)).rgb + texture(uSrc, vUv + uTexel * vec2(0.0, 1.0)).rgb;
  c = c * 2.0 + texture(uSrc, vUv + uTexel * vec2(-1.0, -1.0)).rgb + texture(uSrc, vUv + uTexel * vec2(1.0, -1.0)).rgb;
  c += texture(uSrc, vUv + uTexel * vec2(-1.0, 1.0)).rgb + texture(uSrc, vUv + uTexel * vec2(1.0, 1.0)).rgb;
  o = vec4(c / 12.0 * uGain, 1.0);
}"""

# 合成: 元の絵 ＋ にじみ → 明るすぎる部分をなだらかに丸める → 周辺をわずかに暗く → 階調のしま模様を防ぐ
compFS = """#version 330 core
in vec2 vUv;
uniform sampler2D uScene, uBloom, uAO; uniform float uBloomAmt, uNight, uAOAmt;
uniform int uShade;                  // 4 = 写実（フィルム調の階調）
uniform bool uSapporo;
uniform sampler2D uRays;             // 太陽の光の筋（半分の解像度）
uniform float uRayAmt, uFlare, uAspect;
uniform vec3 uSunUv, uSunCol;        // 画面の中の太陽の位置（xy）
uniform sampler2D uDepthF;           // 奥行き（太陽が建物に隠れているかを見る）
uniform bool uBeams;
uniform vec2 uBeamNF;
uniform sampler2D uMeter;
uniform float uDiskHeight;
out vec4 o;
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec3 shoulder(vec3 x) {
  const float a = 0.8;
  vec3 h = a + (1.0 - a) * tanh((x - a) / (1.0 - a));
  return mix(x, h, step(a, x));
}
// 雲の縁・雪・太陽の白を区別できるように、白飛びしやすい部分を緩やかに圧縮する。
// 開始位置の傾きが 1 のため継ぎ目を作らず、夜の街灯の色も残る。
vec3 skyFilm(vec3 x) {
  x = max(x,.0);
  float photo = uShade >= 4 ? 1. : .0;
  float lum = dot(x,vec3(.26,.63,.11));
  x = max(mix(vec3(lum),x,1.+.041*photo),.0);
  vec3 m = min(x,1.);
  vec3 graded = mix(x, m*m*(3.-2.*m), photo*.11*(1.-step(1.,x)));
  float a = .771-.037*photo+.047*uNight;
  float scale = 1.-a;
  vec3 head = 1.-scale*pow(1.+max(graded-a,.0)/(1.62*scale), vec3(-1.62));
  return mix(graded, head, step(a,graded));
}
// フィルム調の階調: 暗部を少し締め、明るい所はゆるやかに白へ近づける
vec3 film(vec3 x) {
  x = max(x, 0.0);
  vec3 m = min(x, 1.0);
  x = mix(x, mix(m * m * (3.0 - 2.0 * m), x, step(1.0, x)), 0.11);
  const float a = 0.72;
  vec3 h = a + (1.0 - a) * (1.0 - exp(-(x - a) / (1.0 - a)));
  return mix(x, h, step(a, x));
}
// 輪郭をくっきりさせる（周りとの差が大きい所ほど控えめに強める。写真のぼけ・縮小のにじみを補う）
vec3 sharpen(vec3 c) {
  vec2 px = 1.0 / vec2(textureSize(uScene, 0));
  vec3 a = texture(uScene, vUv + vec2(0.0, px.y)).rgb, b = texture(uScene, vUv - vec2(0.0, px.y)).rgb;
  vec3 d = texture(uScene, vUv + vec2(px.x, 0.0)).rgb, e = texture(uScene, vUv - vec2(px.x, 0.0)).rgb;
  vec3 mn = min(c, min(min(a, b), min(d, e))), mx = max(c, max(max(a, b), max(d, e)));
  vec3 amp = sqrt(clamp(min(mn, 1.0 - min(mx, 1.0)) / max(mx, 1e-4), 0.0, 1.0));
  vec3 w = -amp * (uSapporo ? .082 : .16);
  return max((c + (a + b + d + e) * w) / (1.0 + 4.0 * w), 0.0);
}
// ---- レンズフレア: カメラのレンズの中で、太陽の光が反射してできる像
// 太陽がどれだけ見えているか（建物や木に隠れた分だけ弱まる。太陽の円盤のまわりを 9 点で調べる）
float sunVisible() {
  vec2 asp = vec2(uAspect, 1.0), s = uSunUv.xy;
  float v = 0.0;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 u = s + vec2(x, y) * 0.007 / asp;
    v += (u.x < 0.0 || u.x > 1.0 || u.y < 0.0 || u.y > 1.0) ? 0.0 : step(0.99999, textureLod(uDepthF, u, 0.0).r);
  }
  return v / 9.0;
}
float hexD(vec2 p) { p = abs(p); return max(p.x * 0.866 + p.y * 0.5, p.y); }      // 絞りの羽根の形（六角形）
vec3 lensFlare(vec2 uv) {
  vec2 s = uSunUv.xy;
  float vis;
  if (uSapporo) {
    vec4 meter = textureLod(uMeter,vec2(.5),5.);
    vis = meter.z / max(.0001,meter.w);
    if (vis < .0001) return vec3(.0);
    // 部分的に欠けた太陽なら、光が届いている部分の中心を光条の起点にする。
    s = meter.xy/meter.z;
  } else vis = sunVisible();
  if (vis <= 0.0) return vec3(0.0);
  vec2 asp = vec2(uAspect, 1.0);
  vec2 toC = 0.5 - s;                       // 太陽 → 画面の中心
  float edge = smoothstep(0.0, uSapporo ? .077 : .12, min(min(s.x, 1.0 - s.x), min(s.y, 1.0 - s.y)));
  float k = uFlare * vis * edge;
  vec3 warm = normalize(uSunCol + 0.05) * 1.7;
  vec3 fl = vec3(0.0);
  vec2 d0 = (uv - s) * asp;
  float r0 = length(d0), ang = atan(d0.y, d0.x + 1e-10);
  // 太陽のまわりのにじみと、絞りの羽根でできる光の筋（6 本 ＋ 細かい筋）
  fl += warm * (exp(-r0 * 14.0) * (uSapporo ? .31 : .6) + exp(-r0 * 4.5) * 0.07);
  float star = pow(abs(cos(ang * 3.0)), 90.0) + 0.5 * pow(abs(cos(ang * 3.0 + 0.52)), 160.0);
  star += 0.12 * pow(abs(sin(ang * 11.0 + 1.3)), 60.0);
  if (uSapporo) {
    // 微細な光条は望遠で円盤が大きくなるにつれ散らす。
    float aperture = 1.-smoothstep(.009,.10,uDiskHeight);
    float fringe = pow(abs(cos(ang*7.+.22)),78.);
    float iris = .17+.22*aperture+.15*(1.-vis);
    fl += warm * (star*.69 + fringe*.5) * exp(-r0*9.4) * iris;
    fl += warm * vec3(.91,.72,.41) * exp(-abs(d0.y)*222.-r0*4.9)*.142*aperture;
  } else fl += warm * star * exp(-r0 * 5.5) * 0.30;
  // ゴースト: 太陽と画面の中心を結ぶ線の上に並ぶ、色の付いた六角形や丸い像
  const int NG = 7;
  float gp[NG] = float[](0.45, 0.72, 1.05, 1.35, 1.6, 1.85, 2.3);
  float gs[NG] = float[](0.030, 0.055, 0.018, 0.085, 0.040, 0.13, 0.065);
  vec3 gc[NG] = vec3[](vec3(0.9, 0.55, 0.25), vec3(0.35, 0.75, 0.55), vec3(0.95, 0.85, 0.6), vec3(0.35, 0.5, 0.95),
                       vec3(0.8, 0.4, 0.7), vec3(0.3, 0.6, 0.7), vec3(0.9, 0.6, 0.35));
  for (int i = 0; i < NG; i++) {
    vec2 c = s + toC * gp[i];
    float d = (i % 2 == 0 ? hexD((uv - c) * asp) : length((uv - c) * asp)) / gs[i];
    float disc = (1.-smoothstep(.82, 1., d)) * (0.55 + 0.45 * d * d);           // 縁のほうが少し明るい
    float gain = uSapporo ? .113*smoothstep(.028,.35,length(toC*asp)) : .22;
    fl += gc[i] * disc * gain * (1.0 - 0.06 * float(i));
  }
  // 光の輪（ハロー）: 太陽の反対側に大きく、縁が虹色に分かれる
  vec2 hc = s + toC * 1.0;
  float hd = length((uv - hc) * asp);
  vec3 halo = 1.-smoothstep(.0,.03,abs(hd-vec3(.40,.41,.42)));
  fl += halo * (uSapporo ? .036 : .10) * (0.6 + 0.4 * cos(atan(uv.y - hc.y, uv.x - hc.x + 1e-10) * 2.0 + 1.0));
  // まぶしさで、画面全体がうっすら白くかすむ（太陽が中心に近いほど強い）
  fl += warm * 0.02 * (1.0 - smoothstep(0.0, 0.7, length(toC * asp)));
  return fl * k * (uSapporo ? .79 : 1.);
}
vec3 scattering(vec2 uv) {
  float depth = textureLod(uDepthF,uv,.0).r;
  float z = uBeamNF.x*uBeamNF.y / (uBeamNF.y-depth*(uBeamNF.y-uBeamNF.x));
  float d = log2(1.+min(z,226.));
  ivec2 size = textureSize(uRays,0);
  vec2 q = uv*vec2(size)-.5;
  ivec2 p = ivec2(floor(q));
  vec2 f = fract(q);
  vec3 sum = vec3(.0);
  float weight = .0;
  for (int j=0; j<4; ++j) {
    ivec2 offset = ivec2(j&1,j>>1);
    vec4 b = texelFetch(uRays,clamp(p+offset,ivec2(0),size-1),0);
    vec2 xy = mix(1.-f,f,vec2(offset));
    float w = (.19+.81*xy.x*xy.y)*exp2(-4.4*abs(d-b.a));
    sum += b.rgb*w;
    weight += w;
  }
  return sum / max(.031,weight);
}
void main() {
  vec3 c = texture(uScene, vUv).rgb;
  if (uShade >= 3) c = sharpen(c);
  if (uAOAmt > 0.0) {                                       // 物どうしが接する隅を少し暗くする（光っている所は除く）
    float lum = max(c.r, max(c.g, c.b));
    c *= mix(1.0, texture(uAO, vUv).r, uAOAmt * mix(1.0, 1.0 - smoothstep(0.45, 1.1, lum), uNight));
  }
  c += texture(uBloom, vUv).rgb * uBloomAmt;
  if (uRayAmt > 0.0) c += uSunCol * texture(uRays, vUv).r * uRayAmt;
  if (uBeams) c += scattering(vUv);
  if (uFlare > 0.0) c += lensFlare(vUv);
  float l = dot(c, vec3(0.3, 0.55, 0.15));
  c = mix(vec3(l), c, 1.0 + 0.06 * uNight);                 // 夜は色をわずかに濃く
  if (uSapporo) c = skyFilm(c);
  else if (uShade >= 4) c = film(mix(vec3(dot(c, vec3(0.3, 0.55, 0.15))), c, 1.06));
  else c = shoulder(c);
  vec2 q = vUv - 0.5;
  c *= 1.0 - dot(q, q) * 0.22;
  c += (hash(gl_FragCoord.xy) - 0.5) / 255.0;
  o = vec4(max(c, 0.0), 1.0);
}"""


# 太陽の光の筋: 画面の各点から太陽へ向かってたどり、空が見えている割合を数える（建物に隠れた所は筋にならない）
raysFS = """#version 330 core
in vec2 vUv;
uniform sampler2D uDepth;
uniform vec3 uSunUv;
uniform float uAspect;
out vec4 o;
void main() {
  vec2 asp = vec2(uAspect, 1.0);
  vec2 dlt = uSunUv.xy - vUv;
  float dl = length(dlt * asp);
  float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  const int N = 40;
  float acc = 0.0, ws = 0.0;
  for (int i = 0; i < N; i++) {
    float t = (float(i) + jit) / float(N);
    vec2 u = vUv + dlt * t;
    float near = exp(-pow(length((u - uSunUv.xy) * asp) * 3.2, 2.0));      // 太陽のまわりの明るい空だけが筋になる
    float s = 0.35 * near;
    if (u.x >= 0.0 && u.x <= 1.0 && u.y >= 0.0 && u.y <= 1.0) s = step(0.99999, textureLod(uDepth, u, 0.0).r) * near;
    float w = 0.4 + 0.6 * t;
    acc += s * w; ws += w;
  }
  o = vec4(acc / ws * exp(-dl * dl * 2.2), 0.0, 0.0, 1.0);
}"""

# 隅の陰（アンビエントオクルージョン）: 奥行きだけから、近くに物がある所を暗くする。半分の解像度で計算する
aoFS = """#version 330 core
in vec2 vUv;
uniform sampler2D uDepth;
uniform vec2 uTan, uNF, uPx;      // tan(画角/2)×(横縦比, 1) / 手前と奥の距離 / 1 画素の大きさ
out vec4 o;
float lin(float d) { return 2.0 * uNF.x * uNF.y / (uNF.y + uNF.x - (2.0 * d - 1.0) * (uNF.y - uNF.x)); }
vec3 vpos(vec2 uv) { float z = lin(textureLod(uDepth, uv, 0.0).r); return vec3((uv * 2.0 - 1.0) * uTan * z, -z); }
void main() {
  float d = textureLod(uDepth, vUv, 0.0).r;
  if (d >= 1.0) { o = vec4(1.0, 1e6, 0.0, 1.0); return; }
  vec3 p = vpos(vUv);
  float z = -p.z;
  float R = clamp(z * 0.045, 0.45, 9.0);                 // 調べる半径（m）。遠いほど広く
  float prec = z * z / (uNF.x * 1.6e7);                  // この距離での奥行きの刻み（m）
  float fade = (1.0 - smoothstep(0.015, 0.07, prec / R)) * (1.0 - smoothstep(1800.0, 3000.0, z));
  if (fade <= 0.0) { o = vec4(1.0, z, 0.0, 1.0); return; }
  vec3 r1 = vpos(vUv + vec2(uPx.x, 0.0)) - p, l1 = p - vpos(vUv - vec2(uPx.x, 0.0));
  vec3 u1 = vpos(vUv + vec2(0.0, uPx.y)) - p, d1 = p - vpos(vUv - vec2(0.0, uPx.y));
  vec3 dx = abs(r1.z) < abs(l1.z) ? r1 : l1, dy = abs(u1.z) < abs(d1.z) ? u1 : d1;
  vec3 n = normalize(cross(dx, dy));
  vec2 rad = R / (z * uTan) * 0.5;
  float rot = 6.2832 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  float bias = 0.03 * R + prec * 3.0, R2 = R * R, sum = 0.0;
  const int N = 12;
  for (int i = 0; i < N; i++) {
    float t = (float(i) + 0.5) / float(N), a = rot + float(i) * 2.39996;
    vec3 v = vpos(vUv + vec2(cos(a), sin(a)) * rad * t) - p;
    float vv = dot(v, v), f = max(R2 - vv, 0.0);
    sum += f * f * f * max((dot(v, n) - bias) / (vv + 0.01 * R2), 0.0);
  }
  float ao = max(0.0, 1.0 - sum * 5.0 / (float(N) * R2 * R2 * R2) * R);
  o = vec4(mix(1.0, ao, fade), z, 0.0, 1.0);
}"""

# 隅の陰のざらつきをならす（奥行きの近い画素どうしだけを混ぜる）
aoBlurFS = """#version 330 core
in vec2 vUv;
uniform sampler2D uSrc; uniform vec2 uTexel;
out vec4 o;
void main() {
  float z0 = texture(uSrc, vUv).g, sum = 0.0, ws = 0.0;
  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
    vec2 s = texture(uSrc, vUv + vec2(x, y) * uTexel).rg;
    float w = max(0.0, 1.0 - abs(s.g - z0) / (0.04 * z0 + 0.08));
    sum += s.r * w; ws += w;
  }
  o = vec4(sum / max(ws, 1e-4), z0, 0.0, 1.0);
}"""


# ======================================================================= 天気
# 濡れた地面の水たまりと、雨粒の波紋（本体と、映り込みの仕上げの両方で同じ式を使う）
WET_GLSL = precipitation.DROPS + """
float wNoise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(wHash(i), wHash(i + vec2(1, 0)), f.x), mix(wHash(i + vec2(0, 1)), wHash(i + vec2(1, 1)), f.x), f.y);
}
// 水たまり: 0 = しっとり濡れているだけ, 1 = 水が張っている
float puddle(vec2 p) { return smoothstep(0.44, 0.53, wNoise(p * 0.42) * 0.62 + wNoise(p * 1.6 + 5.0) * 0.38); }
// 雨粒が落ちてできる波紋 → 水面の傾き（xz）
vec2 rainRipple(vec2 p, float t) {
  vec2 acc = vec2(0.0);
  for (int k = 0; k < 2; k++) {
    vec2 q = p * (k == 0 ? 2.4 : 3.7) + float(k) * 17.3;
    vec2 c = floor(q);
    float h = wHash(c + 0.37);
    float ph = fract(t * (0.9 + 0.6 * h) + h * 7.0);            // 0 → 1 で 1 つの波紋
    vec2 d = q - c - (0.25 + 0.5 * vec2(wHash(c + 1.1), wHash(c + 2.3)));
    float r = length(d);
    float ring = sin((r - ph * 0.42) * 46.0) * (1.-smoothstep(0.0, 0.07, abs(r - ph * 0.42))) * (1.0 - ph);
    acc += (r > 1e-4 ? d / r : vec2(0.0)) * ring;
  }
  return acc;
}
// 水面では、一滴がつくる複数の輪を時間とともに広げる。
// 波が見分けられないほど遠いときや浅い角度では、ぎらつく前に弱める。
vec2 rainWaves(vec2 p, float t, float pixel) {
  if (pixel >= .073) return vec2(.0);
  vec2 acc = vec2(.0);
  for (int k=0; k<2; ++k) {
    float freq = rainFreq(k);
    vec2 q = p*freq + float(k)*17.3;
    vec2 cell = floor(q);
    float rate;
    float time = rainPhase(cell,t,rate);
    float phase = fract(time);
    vec2 d = fract(q) - rainImpact(cell,floor(time));
    float r = length(d);
    float lead = r - (.38*phase+.017);
    float x = lead*(1.-.36*phase);
    float front = sin(58.*x) * exp2(-775.*x*x);
    float trail = sin(75.*x-.25)*exp2(-310.*(x+.082)*(x+.082));
    float cut = (1.-smoothstep(.282,.324,r))*smoothstep(.0,.028,r);
    float env = smoothstep(.0,.046,phase)*(1.-phase)*(1.-phase*.37);
    float aa = 1.-smoothstep(.018,.15,pixel*freq);
    float ring = (front+.43*trail)*cut*env*aa;
    acc += d*(ring/max(r,.001));
  }
  return acc;
}
"""
# 大気の散乱をまねた空の色（雲・太陽の円盤・星・街明かりは別に足す）。シェーダー「リアル」以上で使う
SKY_GLSL = """
vec3 skyReal(vec3 d) {
  float y = clamp(d.y, 0.0, 1.0);
  float clr = 1.0 - uOvercast, sunF = clamp(1.0 - 2.0 * uNight, 0.0, 1.0), moonF = clamp(2.0 * uNight - 1.0, 0.0, 1.0);
  float mu = dot(d, uSunDir), m = max(mu, 0.0);
  float hz = pow(1.0 - y, 4.0);                                   // 地平線に近いほど空気の層が厚く、白っぽくかすむ
  vec3 c = mix(uZenith * mix(1.0, 0.78, clr * (1.0 - hz)), uHorizon, hz * 0.92 + 0.08 * (1.0 - y));
  c *= 1.0 + 0.10 * mu * mu * clr * sunF;
  c += uSunCol * (0.20 * pow(m, 6.0) + 0.50 * pow(m, 48.0)) * clr * sunF;            // 太陽のまわりの光の輪
  float low = (1.0 - smoothstep(0.05, 0.45, uSunDir.y)) * clr * sunF;                 // 朝夕は、太陽の方角の地平線が染まる
  c += vec3(0.95, 0.42, 0.12) * low * pow(1.0 - y, 6.0) * (0.15 + 0.85 * m * m * m) * 0.55;
  c += vec3(0.30, 0.34, 0.46) * 0.22 * pow(m, 24.0) * clr * moonF;                    // 月のかさ
  if (d.y < 0.0) c = mix(c, uHorizon * 0.93, smoothstep(0.0, 0.05, -d.y));
  return c;
}
"""
# 光の計算（本体だけで使う）: 面のなめらかさに応じた太陽の照り返しと、流れる雲の影
LIGHT_GLSL = """
float ggxSpec(vec3 n, vec3 v, vec3 l, float rough, float f0) {
  vec3 h = normalize(v + l);
  float nl = max(dot(n, l), 0.0), nv = max(dot(n, v), 1e-3), nh = max(dot(n, h), 0.0), vh = max(dot(v, h), 0.0);
  float a = rough * rough, a2 = a * a;
  float dd = nh * nh * (a2 - 1.0) + 1.0;
  float D = a2 / (3.14159 * dd * dd);
  float k = (rough + 1.0) * (rough + 1.0) / 8.0;
  float G = nl / (nl * (1.0 - k) + k) / (nv * (1.0 - k) + k);
  float F = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
  return D * G * F * 0.25;
}
float cloudShade(vec3 p) {
  vec2 cp = ((p.xz - uCam.xz) / 1800.0 + uSunDir.xz / (uSunDir.y + 0.12)) * 1.3 + vec2(uTime * 0.004, uTime * 0.0015);
  float f = vnoise(cp) * 0.5 + vnoise(cp * 2.03 + 11.0) * 0.25 + vnoise(cp * 4.1 + 23.0) * 0.125 + vnoise(cp * 8.3 + 5.0) * 0.0625;
  return smoothstep(0.5, 0.78, f) * 0.75;
}
"""
mainFS = mainFS.replace("//@SKY", SKY_GLSL).replace("//@LIGHT", LIGHT_GLSL)
mainFS = mainFS.replace("//@CITY_MATERIALS", sapporo_shaders.MATERIALS)
skyFS = skyFS.replace("//@SKY", SKY_GLSL)
mainFS = mainFS.replace("//@WET", WET_GLSL)

# 映り込み: 画面に写っているものを、面を鏡にして写し取る（画面内の奥行きをたどる）。
# 本体が α に書いた「映す強さ」のある画素だけ計算する。α = 強さ ＋ 2 × 種類（0 = 濡れた地面, 1 = ガラス・車, 2 = 水面）。
# 札幌の「リアル」以上では光線を実際の街並みにも当て、仕上げ用に反射光と面種別を出力する。
wetFS = """#version 330 core
in vec2 vUv;
uniform sampler2D uScene, uDepth, uNorm;
uniform mat4 uVP, uInvVP;
uniform vec3 uCam, uHorizon, uZenith, uSunDir, uSunCol;
uniform vec2 uNF;
uniform float uTime, uNight, uRain, uOvercast;
uniform int uSteps, uShade;
uniform bool uSapporo;
out vec4 o;
""" + WET_GLSL + SKY_GLSL + sky_shaders.SKY + """
float lin(float d) { return 2.0 * uNF.x * uNF.y / (uNF.y + uNF.x - (2.0 * d - 1.0) * (uNF.y - uNF.x)); }
vec3 skyAt(vec3 d) {
  if (uSapporo) return radiance(d, true);
  vec3 c = uShade >= 3 ? skyReal(d) : mix(uHorizon, uZenith, pow(clamp(d.y, 0.0, 1.0), 0.55));
  return c + vec3(0.11, 0.065, 0.035) * uNight * exp(-max(d.y, 0.0) * 9.0);
}
""" + sapporo_shaders.REFLECTIONS + water_shaders.MIRROR + """
// 画面に写っていない向きの映り込み（ガラス・車）: 空と、向かいの街並みの影絵
vec3 envWall(vec3 R) {
  float az = atan(R.z, R.x) * 7.0;
  float sky = smoothstep(-0.01, 0.01, R.y - (0.03 + 0.22 * wHash(vec2(floor(az), 3.0))));
  vec3 bld = mix(uHorizon, vec3(0.27, 0.28, 0.30), 0.75) * (0.8 + 0.4 * wHash(vec2(floor(az), 8.0))) * (1.0 - 0.8 * uNight);
  return mix(bld, skyAt(R), sky);
}
void main() {
  vec4 sc = textureLod(uScene, vUv, 0.0);
  float k = sc.a;
  int ty = 0;
  if (!uSapporo && k > 1.03) {
    if (k >= 1.97 && k <= 3.03) { ty = 1; k -= 2.0; }
    else if (k >= 3.97 && k <= 5.03) { ty = 2; k -= 4.0; }
    else k = 0.0;                                              // 種類の違う面の境目（輪郭の画素）
    k = clamp(k, 0.0, 1.0);
  }
  if (k < 0.004) { o = uSapporo ? vec4(0.) : vec4(sc.rgb, 1.0); return; }
  float dz = textureLod(uDepth, vUv, 0.0).r;
  vec4 nr = textureLod(uNorm, vUv, 0.);
  float roughness = .1;
  if (uSapporo) {
    if (dz >= 1. || k <= .0) { o = vec4(.0); return; }
    nr /= k;
    ty = clamp(int(nr.w + .01), 0, 2);
    roughness = clamp((nr.w - float(ty)) * 1.25, .035, 1.);
  }
  vec4 w = uInvVP * vec4(vUv * 2.0 - 1.0, dz * 2.0 - 1.0, 1.0);
  vec3 P = w.xyz / w.w;
  vec3 V = P - uCam;
  if (uSapporo) {
    V = (uViewRay * vec3(vUv * 2. - 1., 1.)) * (uNF.x / (1. - dz * (1. - uNF.x / uNF.y)));
    P = uCam + V;
  }
  float dist = length(V);
  V /= dist;
  vec3 N, R;
  float lod, mirror = 1.0;
  if (ty == 0) {
    float pud = puddle(P.xz);
    float rough = 1.0 - 0.88 * pud;                              // 水たまりは鏡のよう、濡れた路面はざらつく
    // 水面・路面の傾き: 路面のうねり ＋ ざらつき（視線の向きに長く伸びる）＋ 雨粒の波紋
    vec2 vd = normalize(V.xz + 1e-5), pd = vec2(-vd.y, vd.x);
    vec2 g = vec2(wNoise(P.xz * 1.9 + vec2(0.3, 0.0)) - wNoise(P.xz * 1.9 - vec2(0.3, 0.0)),
                  wNoise(P.xz * 1.9 + vec2(0.0, 0.3)) - wNoise(P.xz * 1.9 - vec2(0.0, 0.3))) * 0.05;
    float j1 = wHash(gl_FragCoord.xy + 0.5) - 0.5, j2 = wHash(gl_FragCoord.yx * 1.37 + 9.5) - 0.5;
    if (!uSapporo) g += (vd * j1 * 0.085 + pd * j2 * 0.02) * rough;
    else {
      float foot = length(uViewRay[1]) * 2. * dist / float(textureSize(uScene,0).y);
      foot /= max(.045,abs(V.y));
      g *= (.83-.52*pud)*(1.-.89*smoothstep(.12,.87,foot));
      vec2 grain = vec2(wNoise(P.xz * 21.), wNoise(P.xz * 24. + 7.)) - .5;
      g += grain * rough * .046 * (1. - smoothstep(.02,.155,foot));
      if (uRain>.0 && dist<45.) g += rainWaves(P.xz,uTime,foot)*.082*uRain*pud;
      roughness = .43-.30*pud;
    }
    if (!uSapporo && uRain > 0.0 && dist < 45.0) g += rainRipple(P.xz, uTime) * 0.10 * uRain * pud * (1.0 - dist / 45.0);
    N = normalize(vec3(g.x, 1.0, g.y));
    R = reflect(V, N);
    R.y = max(R.y, 0.015);
    R = normalize(R);
    lod = rough * 2.6 + pud * 0.4;
  } else if (ty == 2) {
    // 水面: 本体が書き出した波の向き（川は流れに沿って動く）。平らなら、ここでさざ波を付ける
    vec3 Nb = nr.xyz;
    if (uSapporo && dot(Nb,Nb) > .25) {
      N = normalize(Nb);
    } else if (dot(Nb, Nb) > 0.25 && normalize(Nb).y < 0.9995) {
      Nb = normalize(Nb);
      N = normalize(vec3(Nb.x * 0.75, Nb.y, Nb.z * 0.75));
    } else {
      vec2 q = P.xz * 0.9 + vec2(uTime * 0.25, uTime * 0.17);
      vec2 dn = vec2(wNoise(q + vec2(0.3, 0.0)) - wNoise(q - vec2(0.3, 0.0)), wNoise(q + vec2(0.0, 0.3)) - wNoise(q - vec2(0.0, 0.3)));
      N = normalize(vec3(dn.x * 0.35, 1.0, dn.y * 0.35));
    }
    R = reflect(V, N);
    R.y = uSapporo ? .001 + .5*(R.y+sqrt(R.y*R.y+.00032)) : max(R.y, 0.02);
    R = normalize(R);
    lod = 0.8;
  } else {
    // ガラス・車: 面の向きは、本体が書き出したものを使う
    N = nr.xyz;
    if (dot(N, N) < 0.25) { o = uSapporo ? vec4(.0) : vec4(sc.rgb, 1.0); return; }
    N = normalize(N);
    if (dot(N, V) > 0.0) N = -N;
    R = reflect(V, N);
    if (dot(R, N) < 0.03) R = normalize(R + N * (0.03 - dot(R, N)));
    if (!uSapporo) P += N * (0.06 + dist * 0.004);
    lod = uSapporo ? .12 + roughness * 2.5 : .35;
  }
  vec4 surface = vec4(.0);
  if (uSapporo && ty == 2) {
    surface = waterReflection(P,R,roughness,dist);
    k *= 1.-.23*smoothstep(110.,410.,dist);
    if (surface.a >= .999) { o = vec4(surface.rgb*k,2.); return; }
  }
  if (uSapporo) P += N * (.035 + min(.14, dist * .0005));
  // 映る向きへ少しずつ進み、画面に写っている物に当たる所を探す
  float t = 0.0, st = max(0.10, dist * 0.022), prev = 0.0;
  if (ty != 0 && !uSapporo) t = st * (wHash(gl_FragCoord.xy + 3.7) - 0.5) * 0.9;
  vec2 uv = vUv, hitUv = vec2(-1.0);
  bool inside = true;
  float tHit = 0.0;
  if (mirror > 0.0) for (int i = 0; i < uSteps; i++) {
    prev = t;
    t += st;
    st *= 1.11;
    vec4 c = uVP * vec4(P + R * t, 1.0);
    if (c.w <= 0.0) { inside = false; break; }
    vec2 u2 = c.xy / c.w * 0.5 + 0.5;
    if (u2.x < 0.0 || u2.x > 1.0 || u2.y < 0.0 || u2.y > 1.0) { inside = false; uv = clamp(u2, 0.003, 0.997); break; }
    uv = u2;
    float zs = lin(textureLod(uDepth, u2, 0.0).r);
    float over = c.w - zs;
    if (over > 0.0 && over < (t - prev) * 2.2 + 0.5 + zs * 0.012) {
      float a = prev, b = t;                                   // 当たった所を挟み込んで細かく求める
      for (int j = 0; j < 4; j++) {
        float m = (a + b) * 0.5;
        vec4 cm = uVP * vec4(P + R * m, 1.0);
        vec2 um = cm.xy / cm.w * 0.5 + 0.5;
        if (cm.w - lin(textureLod(uDepth, um, 0.0).r) > 0.0) b = m; else a = m;
      }
      vec4 cb = uVP * vec4(P + R * b, 1.0);
      hitUv = cb.xy / cb.w * 0.5 + 0.5;
      tHit = b;
      break;
    }
  }
  vec3 rc;
  if (uSapporo) {
    float worldT;
    float px = length(uViewRay[1]) * 2. / float(textureSize(uScene, 0).y);
    vec3 env = cityReflection(P, R, dist, roughness, px, worldT);
    rc = env;
    if (hitUv.x >= 0.) {
      // 画面の端、手前の物体の裏、奥行きが飛ぶ境界は地図から求めた像へ連続的に戻す。
      vec2 border = min(hitUv, 1. - hitUv);
      float weight = smoothstep(.012, .12, min(border.x, border.y));
      float ds = lin(textureLod(uDepth, hitUv, 0.).r);
      float z = (uVP * vec4(P + R * tHit, 1.)).w;
      weight *= 1. - smoothstep(.05 + .005 * ds, .32 + .03 * ds, abs(z - ds));
      weight *= smoothstep(.055, .23, tHit);
      weight *= 1. - smoothstep(.45, 1.8, (tHit - worldT) / (1. + .04 * worldT));
      vec3 hc = textureLod(uScene, hitUv, lod + min(tHit * .015, 1.35)).rgb;
      rc = mix(env, min(hc, vec3(5.)), weight);
    }
    // つや消しの窓枠や濡れた石は、鏡のような面より広い範囲の光を拾う。
    vec3 diffuse = mix(uCityAmb, uHorizon, clamp(R.y * .7 + .2, .0, 1.));
    rc = mix(rc, diffuse, smoothstep(.16, .68, roughness) * .64);
    if (ty == 1) rc *= vec3(.89, .984, 1.06);
    if (ty == 2) rc = mix(rc, surface.rgb, surface.a);
    // 水面には既に反射像のミップマップを使った。路面は負、ガラス・金属は正の反射率。
    o = ty == 2 ? vec4(rc*k,2.) : vec4(rc, ty == 0 ? -k : k);
    return;
  } else if (ty == 1) {
    vec3 env = envWall(R);
    rc = env;
    if (hitUv.x >= 0.0) {
      vec3 hc = min(textureLod(uScene, hitUv, lod + min(tHit * 0.02, 1.2)).rgb, vec3(6.0));
      float ef = smoothstep(0.0, 0.05, min(min(hitUv.x, 1.0 - hitUv.x), min(hitUv.y, 1.0 - hitUv.y)));   // 画面の端では影絵へなじませる
      rc = mix(env, hc, ef * mirror);
    } else if (inside && mirror > 0.0) {
      rc = mix(env, textureLod(uScene, uv, lod + 1.0).rgb, 0.6 * mirror);
    }
  } else if (hitUv.x >= 0.0) {
    rc = textureLod(uScene, hitUv, lod + min(tHit * 0.03, 1.5)).rgb;
  } else {
    // 当たらなかった: 進んだ先に写っているもの（遠くの建物・空・光のにじみ）を、遠景として映す
    vec3 far = textureLod(uScene, uv, lod + 1.0).rgb;
    float edge = inside ? 1.0 : 0.55;
    rc = mix(skyAt(R), far, edge);
  }
  o = vec4(sc.rgb + rc * k, 1.0);
}"""

# 雨粒・雪片: カメラのまわりの箱の中に降らせる（頂点は番号から計算するので、頂点データは持たない）
precipVS = """#version 330 core
uniform mat4 uVP;
uniform vec3 uCam, uRight, uUp, uWind;
uniform float uTime, uKind, uBox, uPxAng;      // uKind: 0 = 雨, 1 = 雪 / uPxAng: 距離 1 m での 1 画素の大きさ
out vec2 vQ; out float vA;
float h1(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
void main() {
  int id = gl_VertexID / 6, c = gl_VertexID % 6;
  vec2 q = vec2((c == 1 || c == 2 || c == 4) ? 1.0 : 0.0, (c == 2 || c == 4 || c == 5) ? 1.0 : 0.0);
  float f = float(id);
  vec3 s = vec3(h1(f * 1.17 + 0.13), h1(f * 2.31 + 0.71), h1(f * 3.73 + 1.37)) * uBox;
  float r = h1(f * 5.11 + 2.9);
  vec3 vel = uKind < 0.5 ? vec3(uWind.x, -(8.0 + 3.0 * r), uWind.z) : vec3(uWind.x * 0.45, -(0.8 + 0.7 * r), uWind.z * 0.45);
  vec3 p = s + vel * uTime;
  if (uKind > 0.5) p.xz += vec2(sin(uTime * (0.7 + r) + f), cos(uTime * (0.6 + r * 0.8) + f * 1.3)) * 0.22;     // 雪はゆらゆら落ちる
  p = mod(p - uCam + uBox * 0.5, uBox) - uBox * 0.5;           // カメラのまわりの箱の中で繰り返す
  float dist = length(p);
  vec3 wp = p + uCam;
  float px = max(dist, 0.3) * uPxAng;
  vec3 pos;
  if (uKind < 0.5) {
    vec3 d = normalize(vel);
    vec3 side = normalize(cross(d, p) + 1e-6);
    float len = 0.32 + 0.3 * r, wid = max(0.005, px * 1.15);
    pos = wp + d * (q.y - 0.5) * len + side * (q.x - 0.5) * wid;
    vA = 0.42 * min(1.0, 0.005 / (px * 1.15) + 0.32);            // 1 画素より細い粒は、その分うすく描く
  } else {
    float sz0 = 0.016 + 0.028 * r, sz = max(sz0, px * 1.7);
    pos = wp + (uRight * (q.x - 0.5) + uUp * (q.y - 0.5)) * sz;
    vA = 0.92 * min(1.0, sz0 / (px * 1.7) + 0.28);
  }
  vA *= smoothstep(uKind < 0.5 ? 0.25 : 1.2, uKind < 0.5 ? 1.3 : 3.6, dist) * (1.0 - smoothstep(uBox * 0.36, uBox * 0.5, dist));
  vQ = q;
  gl_Position = uVP * vec4(pos, 1.0);
}"""

precipFS = """#version 330 core
in vec2 vQ; in float vA;
uniform vec3 uCol; uniform float uKind, uAmt;
out vec4 o;
void main() {
  float a;
  if (uKind < 0.5) a = (1.0 - abs(vQ.x - 0.5) * 2.0) * smoothstep(0.0, 0.3, vQ.y) * (1.-smoothstep(0.55, 1.0, vQ.y));
  else a = 1.0 - smoothstep(0.45, 1.0, length(vQ - 0.5) * 2.0);
  o = vec4(uCol, a * vA * uAmt);
}"""
