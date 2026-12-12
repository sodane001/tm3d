/* TM3D Viewer — 独自3D地図形式 .tm3d の WebGL2 ビューア（外部ライブラリ不要）
 * 仕様: docs/TM3D_SPEC.md
 */
'use strict';

// ======================================================================= TM3D パーサ
const TM3D = (() => {
  const CRC_TABLE = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1;
      t[n] = c >>> 0;
    }
    return t;
  })();
  function crc32(u8) {
    let c = 0xFFFFFFFF;
    for (let i = 0; i < u8.length; i++) c = CRC_TABLE[(c ^ u8[i]) & 0xFF] ^ (c >>> 8);
    return (c ^ 0xFFFFFFFF) >>> 0;
  }
  async function inflate(u8) {
    const stream = new Blob([u8]).stream().pipeThrough(new DecompressionStream('deflate'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const td = new TextDecoder('utf-8');
  const fourcc = (u8, o) => String.fromCharCode(u8[o], u8[o + 1], u8[o + 2], u8[o + 3]);
  // 境界を気にせず型付き配列を切り出す（コピー）
  const typed = (u8, off, Ctor, count) =>
    new Ctor(u8.buffer.slice(u8.byteOffset + off, u8.byteOffset + off + count * Ctor.BYTES_PER_ELEMENT));

  function decodeMesh(p) {
    const dv = new DataView(p.buffer, p.byteOffset, p.byteLength);
    const nl = dv.getUint16(0, true);
    const name = td.decode(p.subarray(2, 2 + nl));
    let off = 2 + nl + ((4 - ((2 + nl) % 4)) % 4);
    const layer = dv.getUint8(off), mask = dv.getUint8(off + 1), texture = dv.getUint16(off + 2, true);
    const n = dv.getUint32(off + 4, true), m = dv.getUint32(off + 8, true);
    off += 12;
    const mesh = { name, layer, texture, count: n };
    mesh.positions = typed(p, off, Float32Array, n * 3); off += n * 12;
    if (mask & 1) { mesh.normals = typed(p, off, Float32Array, n * 3); off += n * 12; }
    if (mask & 2) { mesh.colors = typed(p, off, Uint8Array, n * 4); off += n * 4; }
    if (mask & 4) { mesh.uvs = typed(p, off, Float32Array, n * 2); off += n * 8; }
    if (mask & 8) { mesh.features = typed(p, off, Uint32Array, n); off += n * 4; }
    mesh.indices = typed(p, off, Uint32Array, m);
    return mesh;
  }

  async function parse(buffer) {
    const u8 = new Uint8Array(buffer);
    const dv = new DataView(buffer);
    if (u8.length < 64 || fourcc(u8, 0) !== 'TM3D') throw new Error('TM3D ファイルではありません');
    const vmaj = dv.getUint16(4, true), vmin = dv.getUint16(6, true);
    if (vmaj !== 1) throw new Error(`未対応のバージョンです (${vmaj}.${vmin})`);
    const out = {
      version: `${vmaj}.${vmin}`,
      origin: { lat: dv.getFloat64(12, true), lon: dv.getFloat64(20, true), alt: dv.getFloat64(28, true) },
      meta: {}, textures: new Map(), grounds: [], meshes: [], features: [], pois: [], heightfields: [], pins: [],
    };
    const count = dv.getUint32(36, true);
    let off = 64;
    for (let i = 0; i < count; i++) {
      const type = fourcc(u8, off);
      const flags = dv.getUint32(off + 4, true);
      const len = Number(dv.getBigUint64(off + 8, true));
      let payload = u8.subarray(off + 16, off + 16 + len);
      const crc = dv.getUint32(off + 16 + len, true);
      off += 16 + len + 4;
      if (crc32(payload) !== crc) throw new Error(`チャンク ${type} が破損しています (CRC 不一致)`);
      if (flags & 1) payload = await inflate(payload);
      const pdv = new DataView(payload.buffer, payload.byteOffset, payload.byteLength);
      switch (type) {
        case 'META': out.meta = JSON.parse(td.decode(payload)); break;
        case 'TEXR': {
          const id = pdv.getUint16(0, true), fmt = pdv.getUint16(2, true), size = pdv.getUint32(4, true);
          out.textures.set(id, { format: fmt, data: payload.slice(8, 8 + size) });
          break;
        }
        case 'GRND': {
          const n = pdv.getUint32(0, true);
          for (let k = 0; k < n; k++) {
            const b = 4 + k * 24;
            out.grounds.push({
              texture: pdv.getUint16(b, true),
              bounds: [0, 1, 2, 3].map(j => pdv.getFloat32(b + 4 + j * 4, true)),
              elevation: pdv.getFloat32(b + 20, true),
            });
          }
          break;
        }
        case 'MESH': out.meshes.push(decodeMesh(payload)); break;
        case 'HGHT': {
          const n = pdv.getUint32(0, true);
          let o = 4;
          for (let k = 0; k < n; k++) {
            const nx = pdv.getUint32(o, true), ny = pdv.getUint32(o + 4, true);
            const bounds = [0, 1, 2, 3].map(j => pdv.getFloat32(o + 8 + j * 4, true));
            o += 24;
            out.heightfields.push({ nx, ny, bounds, h: typed(payload, o, Float32Array, nx * ny) });
            o += nx * ny * 4;
          }
          break;
        }
        case 'FEAT': out.features = JSON.parse(td.decode(payload)); break;
        case 'POIS': out.pois = JSON.parse(td.decode(payload)); break;
        case 'PINS': out.pins = JSON.parse(td.decode(payload)); break;
        default: console.info('未知のチャンクを読み飛ばしました:', type);
      }
    }
    return out;
  }
  // PINS チャンクだけを差し替えた新しいファイルを作る（他のチャンクはそのままコピー）
  function withPins(buffer, pins) {
    const u8 = new Uint8Array(buffer), dv = new DataView(buffer);
    const count = dv.getUint32(36, true);
    const parts = [u8.slice(0, 64)];
    let off = 64, kept = 0;
    for (let i = 0; i < count; i++) {
      const type = fourcc(u8, off);
      const len = Number(dv.getBigUint64(off + 8, true));
      const end = off + 16 + len + 4;
      if (type !== 'PINS') { parts.push(u8.subarray(off, end)); kept++; }
      off = end;
    }
    if (pins.length) {
      const payload = new TextEncoder().encode(JSON.stringify(pins));
      const hdr = new Uint8Array(16), hv = new DataView(hdr.buffer);
      hdr.set([80, 73, 78, 83]);  // 'PINS'
      hv.setUint32(4, 0, true);
      hv.setBigUint64(8, BigInt(payload.length), true);
      const crc = new Uint8Array(4);
      new DataView(crc.buffer).setUint32(0, crc32(payload), true);
      parts.push(hdr, payload, crc);
      kept++;
    }
    new DataView(parts[0].buffer).setUint32(36, kept, true);
    if (new DataView(parts[0].buffer).getUint16(6, true) < 1) new DataView(parts[0].buffer).setUint16(6, 1, true);
    return new Blob(parts, { type: 'application/octet-stream' });
  }
  return { parse, withPins };
})();

// ======================================================================= 行列ユーティリティ（列優先）
const V = {
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  norm: a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
};
const M4 = {
  perspective(fovy, aspect, n, f) {
    const t = 1 / Math.tan(fovy / 2), o = new Float32Array(16);
    o[0] = t / aspect; o[5] = t; o[10] = (f + n) / (n - f); o[11] = -1; o[14] = 2 * f * n / (n - f);
    return o;
  },
  ortho(l, r, b, t, n, f) {
    const o = new Float32Array(16);
    o[0] = 2 / (r - l); o[5] = 2 / (t - b); o[10] = -2 / (f - n);
    o[12] = -(r + l) / (r - l); o[13] = -(t + b) / (t - b); o[14] = -(f + n) / (f - n); o[15] = 1;
    return o;
  },
  lookAt(e, c, up) {
    const z = V.norm(V.sub(e, c)), x = V.norm(V.cross(up, z)), y = V.cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -V.dot(x, e), -V.dot(y, e), -V.dot(z, e), 1]);
  },
  mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
    return o;
  },
  invert(m) {
    const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
    const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10,
      b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12,
      b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30,
      b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
    const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    const d = 1 / det;
    return new Float32Array([
      (a11 * b11 - a12 * b10 + a13 * b09) * d, (a02 * b10 - a01 * b11 - a03 * b09) * d,
      (a31 * b05 - a32 * b04 + a33 * b03) * d, (a22 * b04 - a21 * b05 - a23 * b03) * d,
      (a12 * b08 - a10 * b11 - a13 * b07) * d, (a00 * b11 - a02 * b08 + a03 * b07) * d,
      (a32 * b02 - a30 * b05 - a33 * b01) * d, (a20 * b05 - a22 * b02 + a23 * b01) * d,
      (a10 * b10 - a11 * b08 + a13 * b06) * d, (a01 * b08 - a00 * b10 - a03 * b06) * d,
      (a30 * b04 - a31 * b02 + a33 * b00) * d, (a21 * b02 - a20 * b04 - a23 * b00) * d,
      (a11 * b07 - a10 * b09 - a12 * b06) * d, (a00 * b09 - a01 * b07 + a02 * b06) * d,
      (a31 * b01 - a30 * b03 - a32 * b00) * d, (a20 * b03 - a21 * b01 + a22 * b00) * d]);
  },
  xform(m, p) {
    const x = p[0], y = p[1], z = p[2];
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    return [(m[0] * x + m[4] * y + m[8] * z + m[12]) / w, (m[1] * x + m[5] * y + m[9] * z + m[13]) / w,
      (m[2] * x + m[6] * y + m[10] * z + m[14]) / w, w];
  },
};

// ======================================================================= シェーダ
const SRC = {
  mainVS: `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNor;
layout(location=2) in vec4 aCol;
layout(location=3) in vec2 aUv;
layout(location=4) in float aFeat;
uniform mat4 uVP, uLightVP, uModel;
out vec3 vPos, vNor; out vec4 vCol, vLight; out vec2 vUv; out float vFeat;
void main() {
  vec3 p = (uModel * vec4(aPos, 1.0)).xyz;
  vPos = p; vNor = aNor; vCol = aCol; vUv = aUv; vFeat = aFeat;
  vLight = uLightVP * vec4(p + aNor * 0.35, 1.0);
  gl_Position = uVP * vec4(p, 1.0);
}`,
  mainFS: `#version 300 es
precision highp float;
precision highp sampler2DShadow;
in vec3 vPos, vNor; in vec4 vCol, vLight; in vec2 vUv; in float vFeat;
uniform int uMode;            // 0 = 頂点色メッシュ, 1 = 航空写真の地形, 2 = 写真テクスチャ付き建物, 5 = 頂点色メッシュ（木・水。光らせない）
uniform sampler2D uTex;
uniform sampler2DShadow uShadow;
uniform bool uShadowOn, uWindows;
uniform vec3 uSunDir, uSunCol, uAmb, uHorizon, uCam;
uniform float uSel, uFog;
uniform vec4 uTint;           // a > 0 のとき頂点色の代わりに使う（ピン）
uniform float uNight;         // 0 = 昼, 1 = 夜
uniform vec4 uNoWin;          // 窓明かりを付けない建物 ID（最大 4）
uniform sampler2D uLightMap;  // 夜の光（RGB）と地面の高さ（A）
uniform sampler2D uFeatTex;   // 建物ごとの情報（R: 夜の分類, G: 高さ / 1.5 m）
uniform float uTime;
uniform vec4 uLightB;         // ライトマップの範囲（ENU: x0, y0, x1, y1）
uniform vec2 uGround;         // 地面の高さの復元（offset, scale）
out vec4 outColor;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
// 夜の窓明かり: 建物の種類（cls）ごとに窓の形・点灯率・色を変える。
// 壁の位置（水平方向・地面からの高さ）と建物 ID だけで決まるので、重なった面でも同じ結果になる。
// cls: 0 その他 1 オフィス 2 商業 3 ホテル 4 住宅 5 公共・学校 6 医療 7 飲食・娯楽 8 駐車場・倉庫 9 駅
vec3 windowLight(vec3 p, vec3 n, float hag, float dist, int cls, float bh, float fh, vec3 alb) {
  vec2 tg = normalize(vec2(-n.z, n.x) + 1e-5);
  float along = dot(p.xz, tg);
  vec2 csz = vec2(2.6, 3.4);
  vec4 wr = vec4(0.14, 0.86, 0.28, 0.88);
  if (cls == 1 || cls == 6) { csz = vec2(3.0, 3.8); wr = vec4(0.05, 0.95, 0.22, 0.86); }        // 横長の連続窓
  else if (cls == 3) { csz = vec2(3.6, 3.1); wr = vec4(0.32, 0.68, 0.25, 0.85); }               // 細い客室の窓
  else if (cls == 4) { csz = vec2(3.4, 2.9); wr = vec4(0.12, 0.62, 0.06, 0.8); }                // 掃き出し窓
  else if (cls == 2 || cls == 7 || cls == 9) { csz = vec2(3.2, 4.0); wr = vec4(0.08, 0.92, 0.25, 0.85); }
  vec2 c = vec2(along / csz.x, hag / csz.y), cell = floor(c), f = fract(c);
  float side = floor(atan(n.z, n.x) * 2.0);
  float r = hash(cell + vec2(side * 17.0, side * 5.0) + fh * 13.0);
  vec2 zone = floor(vec2(along / 30.0, side));
  float zr = hash(zone + 3.1 + fh * 7.0);
  float lo = 0.18, hi = 0.8, floorP = 0.18, curtain = 0.15, bright = 0.85;
  vec3 c1 = vec3(1.0, 0.78, 0.5), c2 = vec3(1.0, 0.92, 0.78), c3 = vec3(0.8, 0.9, 1.0);   // 電球色・昼白色・昼光色
  if (cls == 1) { lo = 0.35; hi = 0.9; floorP = 0.45; curtain = 0.0; c1 = vec3(0.86, 0.93, 1.0); c2 = vec3(0.95, 0.97, 1.0); c3 = vec3(0.8, 0.88, 1.0); bright = 0.9; }
  else if (cls == 2) { lo = 0.5; hi = 0.9; floorP = 0.5; curtain = 0.0; c1 = vec3(1.0, 0.9, 0.72); c2 = vec3(1.0, 0.95, 0.86); c3 = vec3(0.92, 0.95, 1.0); bright = 1.0; }
  else if (cls == 3) { lo = 0.3; hi = 0.7; floorP = 0.05; curtain = 0.55; c1 = vec3(1.0, 0.72, 0.42); c2 = vec3(1.0, 0.8, 0.55); c3 = vec3(1.0, 0.86, 0.66); bright = 0.8; }
  else if (cls == 4) { lo = 0.22; hi = 0.6; floorP = 0.0; curtain = 0.6; c1 = vec3(1.0, 0.7, 0.4); c2 = vec3(1.0, 0.8, 0.56); c3 = vec3(0.95, 0.9, 0.8); bright = 0.7; }
  else if (cls == 5) { lo = 0.03; hi = 0.15; floorP = 0.04; curtain = 0.0; c1 = vec3(0.85, 0.92, 1.0); c2 = c1; c3 = vec3(1.0, 0.9, 0.75); bright = 0.75; }
  else if (cls == 6) { lo = 0.55; hi = 0.85; floorP = 0.35; curtain = 0.2; c1 = vec3(0.88, 0.95, 1.0); c2 = vec3(0.95, 1.0, 0.98); c3 = c1; bright = 0.85; }
  else if (cls == 7) { lo = 0.5; hi = 0.9; floorP = 0.15; curtain = 0.1; c1 = vec3(1.0, 0.55, 0.75); c2 = vec3(0.65, 0.55, 1.0); c3 = vec3(1.0, 0.8, 0.45); bright = 1.0; }
  else if (cls == 8) { lo = 0.02; hi = 0.08; floorP = 0.0; curtain = 0.0; bright = 0.5; }
  else if (cls == 9) { lo = 0.7; hi = 0.95; floorP = 0.5; curtain = 0.0; c1 = vec3(0.9, 0.95, 1.0); c2 = c1; c3 = vec3(1.0, 0.95, 0.85); bright = 1.0; }
  float ratio = mix(lo, hi, zr);
  float floorOn = step(1.0 - floorP, hash(vec2(cell.y, zone.x) + 9.7 + fh));
  float lit = max(step(1.0 - ratio, r), floorOn * step(0.08, r));
  float win = step(wr.x, f.x) * step(f.x, wr.y) * step(wr.z, f.y) * step(f.y, wr.w);
  float tone = fract(r * 7.31 + zr * 3.0);
  vec3 wc = tone < 0.5 ? c1 : tone < 0.8 ? c2 : c3;
  if (cls == 7 && tone > 0.85) wc = vec3(0.3, 0.9, 1.0);                     // ネオンの青
  wc = mix(wc, (c1 + c2) * 0.5, floorOn * 0.5);
  float cur = step(1.0 - curtain, fract(r * 23.3));                         // カーテン越しの色付きの明かり
  vec3 curCol = mix(vec3(1.0, 0.75, 0.5), vec3(0.95, 0.6, 0.55), fract(r * 5.7));
  wc = mix(wc, wc * curCol * 0.6, cur);
  if (cls == 4 && fract(r * 41.7) > 0.9)                                     // テレビの青いちらつき
    wc = mix(wc, vec3(0.45, 0.6, 1.0) * (0.75 + 0.25 * sin(uTime * 9.0 + r * 50.0)), 0.7);
  float inner = mix(0.75, 1.1, f.y);
  if (hag < 3.6) {                                                           // 1 階: 店先・ロビー
    win = step(0.45, hag) * step(hag, 3.0) * step(0.04, f.x) * step(f.x, 0.96);
    float gp = (cls == 2 || cls == 7 || cls == 9) ? 0.92 : (cls == 1 || cls == 3 || cls == 6) ? 0.7 :
               cls == 4 ? 0.25 : (cls == 5 || cls == 8) ? 0.15 : 0.6;
    lit = step(1.0 - gp, r);
    wc = cls == 7 ? mix(vec3(1.0, 0.5, 0.7), vec3(1.0, 0.85, 0.5), step(0.5, fract(r * 3.3))) :
         (cls == 1 || cls == 6) ? vec3(0.92, 0.96, 1.0) : vec3(1.0, 0.86, 0.66);
    inner = (cls == 2 || cls == 7) ? 1.6 : 1.25;
  }
  if (cls == 8) {                                                            // 立体駐車場: 各階に蛍光灯の帯
    win = step(0.55, f.y) * step(f.y, 0.75);
    lit = step(0.4, zr);
    wc = vec3(0.75, 0.9, 0.85) * 0.5;
  }
  float fade = clamp(1.0 - dist / 2500.0, 0.35, 1.0);
  vec3 e = wc * win * lit * inner * (0.55 + 0.35 * fract(r * 13.7)) * bright * fade;
  if (bh > 45.0 && (cls == 1 || cls == 2 || cls == 3) && fh > 0.55) {       // 高層ビルの頂部の照明
    float top = smoothstep(bh - 3.2, bh - 0.8, hag) * step(hag, bh + 0.5);
    e += mix(vec3(1.0, 0.95, 0.85), vec3(0.75, 0.85, 1.0), step(0.8, fh)) * top * 1.1 * fade;
  }
  if ((cls == 5 && fh > 0.4) || (cls == 2 && fh > 0.8))                    // 外壁を下から照らすライトアップ
    e += alb * vec3(1.0, 0.8, 0.55) * exp(-hag / 9.0) * 1.3 * fade;
  return e;
}
float shadowAt() {
  if (!uShadowOn) return 1.0;
  vec3 p = vLight.xyz / vLight.w * 0.5 + 0.5;
  if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z > 1.0) return 1.0;
  vec2 ts = 1.0 / vec2(textureSize(uShadow, 0));
  float s = 0.0;
  for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
    s += texture(uShadow, vec3(p.xy + vec2(i, j) * ts, p.z - 0.0004));
  return s / 9.0;
}
void main() {
  vec3 n = normalize(vNor);
  float dist = length(uCam - vPos);
  float sunUp = clamp(uSunDir.y * 3.0, 0.0, 1.0);
  float sh = shadowAt();
  vec3 col;
  vec3 alb = vec3(0.0), emis = vec3(0.0);
  // 夜の光と地面の高さ
  vec2 luv = vec2((vPos.x - uLightB.x) / (uLightB.z - uLightB.x), (uLightB.w + vPos.z) / (uLightB.w - uLightB.y));
  vec4 lm = texture(uLightMap, luv);
  float inb = step(0.0, luv.x) * step(luv.x, 1.0) * step(0.0, luv.y) * step(luv.y, 1.0);
  float gz = lm.a * 255.0 / uGround.y - uGround.x;
  float hag = vPos.y - gz;                                   // 地面からの高さ
  int cls = 0; float bh = 0.0, fh = fract(floor(vFeat + 0.5) * 0.6180339);   // 整数にしてから（補間の誤差で窓がざらつかないように）
  if (vFeat > 0.5) {
    int id = int(vFeat + 0.5);
    vec4 fi = texelFetch(uFeatTex, ivec2(id % 1024, id / 1024), 0);
    cls = int(fi.r * 255.0 + 0.5); bh = fi.g * 255.0 * 1.5;
  }
  bool noWin = abs(vFeat - uNoWin.x) < 0.5 || abs(vFeat - uNoWin.y) < 0.5 || abs(vFeat - uNoWin.z) < 0.5 || abs(vFeat - uNoWin.w) < 0.5;
  if (uMode == 1) {
    vec3 photo = texture(uTex, vUv).rgb;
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
    col = photo * mix(vec3(0.62, 0.66, 0.74), vec3(1.06, 1.03, 0.98), sh * sunUp);
    alb = photo;
  } else if (uMode == 3) {
    // 看板: 昼は普通に照らされ、夕方〜夜は内照式で光る
    vec3 photo = texture(uTex, vUv).rgb;
    float diff = max(dot(n, uSunDir), 0.0);
    vec3 hemi = mix(vec3(0.62, 0.64, 0.7), vec3(0.78, 0.8, 0.85), n.y * 0.5 + 0.5);
    float glow = 1.0 - sunUp;
    col = photo * (hemi * mix(1.0, 0.35, glow) + uSunCol * diff * sh * 0.45) + photo * glow * 0.95;
    alb = photo * 0.3; emis = photo * 1.05;
  } else if (uMode == 4) {
    // 街路（車道・歩道・芝生）: 材質の色に航空写真の濃淡を混ぜる。α = 写真を混ぜる割合
    vec3 photo = texture(uTex, vUv).rgb;
    float lp = dot(photo, vec3(0.3, 0.55, 0.15));
    vec3 m = mix(vCol.rgb * (0.72 + 0.6 * lp), photo, vCol.a);
    float nearF = clamp(1.0 - dist / 80.0, 0.0, 1.0);
    if (nearF > 0.0) m *= 1.0 + (vnoise(vPos.xz * 7.0) * 0.5 + vnoise(vPos.xz * 23.0) * 0.5 - 0.5) * 0.18 * nearF;
    vec3 up = mix(vec3(0.62, 0.66, 0.74), vec3(1.06, 1.03, 0.98), sh * sunUp);
    vec3 hemi = mix(uAmb * vec3(0.55, 0.52, 0.5), uAmb, n.y * 0.5 + 0.5) + uSunCol * max(dot(n, uSunDir), 0.0) * sh;
    col = m * mix(hemi, up, clamp(n.y, 0.0, 1.0));
    alb = m;
  } else if (uMode == 2) {
    vec3 photo = texture(uTex, vUv).rgb;
    vec2 tsz = vec2(textureSize(uTex, 0));
    float mag = clamp(1.5 - length(fwidth(vUv) * tsz), 0.0, 1.0);   // 近づいて拡大表示のとき輪郭を強調
    if (mag > 0.0) {
      vec2 o = 1.0 / tsz;
      vec3 blur = (texture(uTex, vUv + vec2(o.x, 0)).rgb + texture(uTex, vUv - vec2(o.x, 0)).rgb +
                   texture(uTex, vUv + vec2(0, o.y)).rgb + texture(uTex, vUv - vec2(0, o.y)).rgb) * 0.25;
      photo = clamp(photo + (photo - blur) * 0.5 * mag, 0.0, 1.0);
    }
    float diff = max(dot(n, uSunDir), 0.0);
    vec3 hemi = mix(vec3(0.58, 0.6, 0.66), vec3(0.72, 0.74, 0.8), n.y * 0.5 + 0.5);
    col = photo * (hemi + uSunCol * diff * sh * 0.55) * 1.05;
    alb = photo;
    if (uNight > 0.0 && abs(n.y) < 0.4 && hag > 0.3 && !noWin) emis = windowLight(vPos, n, hag, dist, cls, bh, fh, photo);   // 夜の窓（ライトアップの塔は除く）
    if (uSel > 0.0 && abs(vFeat - uSel) < 0.5) col = mix(col, vec3(1.0, 0.55, 0.12), 0.45);
  } else {
    vec3 base = uTint.a > 0.0 ? uTint.rgb : vCol.rgb;
    float glass = 0.0;
    alb = base;
    if (vCol.a > 0.9 && vCol.a < 0.998 && uTint.a <= 0.0 && uMode != 5) emis = base * 1.7;   // 街灯の灯具など（夜に光る）。木と水の a は別の意味（揺れ・水しぶき）
    if (uWindows && vUv.x >= 0.0 && abs(n.y) < 0.5) {
      float h = vUv.y;
      vec2 f = fract(vec2(vUv.x / 2.8, h / 3.3));
      float w = step(0.18, f.x) * step(f.x, 0.82) * step(0.30, f.y) * step(f.y, 0.88);
      if (h < 3.6) w = step(0.5, h) * step(h, 3.0) * step(0.06, f.x) * step(f.x, 0.94);
      w *= clamp(1.25 - dist / 700.0, 0.25, 1.0);
      glass = w;
      base = mix(base, vec3(0.23, 0.29, 0.36), w * 0.8);
      if (uNight > 0.0 && hag > 0.3) emis = windowLight(vPos, n, hag, dist, cls, bh, fh, base);
    }
    // 写真のない建物（PLATEAU のテクスチャなし）にも夜の窓明かり
    if (uNight > 0.0 && vFeat > 0.5 && vUv.x < 0.0 && abs(n.y) < 0.4 && hag > 0.3 && !noWin && uTint.a <= 0.0)
      emis = windowLight(vPos, n, hag, dist, cls, bh, fh, base);
    float diff = max(dot(n, uSunDir), 0.0);
    vec3 hemi = mix(uAmb * vec3(0.55, 0.52, 0.5), uAmb, n.y * 0.5 + 0.5);
    col = base * (hemi + uSunCol * diff * sh);
    if (glass > 0.0) {
      vec3 v = normalize(uCam - vPos), r = reflect(-v, n);
      float fres = pow(1.0 - max(dot(v, n), 0.0), 3.0);
      col += glass * (0.10 + 0.35 * fres) * mix(uHorizon, vec3(0.55, 0.7, 0.9), clamp(r.y * 2.0, 0.0, 1.0));
      col += glass * pow(max(dot(r, uSunDir), 0.0), 60.0) * sh * uSunCol * 0.8;
    }
    if (uSel > 0.0 && abs(vFeat - uSel) < 0.5) col = mix(col, vec3(1.0, 0.55, 0.12), 0.5);
  }
  if (uNight > 0.0) {
    // 夜: 月明かり ＋ 街灯・店先の光（ライトマップ）＋ 自ら光るもの
    vec3 lamp = lm.rgb * lm.rgb * 2.0 * inb;
    lamp *= exp(-max(hag, 0.0) / 7.0) * (n.y > 0.5 ? 1.0 : 0.8);
    vec3 moon = vec3(0.05, 0.06, 0.1) * (0.55 + 0.45 * max(n.y, 0.0)) + vec3(0.03, 0.035, 0.05) * sh * max(dot(n, uSunDir), 0.0);
    lamp = lamp * 1.15 / (1.0 + lamp * 0.6);                 // 強い光は頭打ちにして白飛びを防ぐ
    vec3 nightCol = alb * (moon + lamp) + emis;
    col = mix(col, nightCol, uNight);
  }
  float fog = 1.0 - exp(-pow(dist * uFog, 2.0));
  outColor = vec4(mix(col, uHorizon, fog), 1.0);
}`,
  depthVS: `#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uLightVP;
void main() { gl_Position = uLightVP * vec4(aPos, 1.0); }`,
  depthFS: `#version 300 es
precision mediump float; out vec4 o; void main() { o = vec4(1.0); }`,
  glowVS: `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aCol;
layout(location=2) in vec2 aSB;      // 大きさ（m）, 点滅
uniform mat4 uVP; uniform float uPx, uTime, uNight;
out vec3 vC; out float vA;
void main() {
  vec4 c = uVP * vec4(aPos, 1.0);
  gl_Position = c;
  float px = aSB.x * uPx / max(c.w, 0.5) * 3.2;            // にじみを含めた直径（画素）
  gl_PointSize = clamp(px, 2.5, 160.0);
  float blink = aSB.y > 0.5 ? smoothstep(0.35, 0.5, abs(fract(uTime * 0.55 + aPos.x * 0.017) - 0.5) * 2.0) : 1.0;
  vA = uNight * blink * clamp(px / 2.5, 0.25, 1.0) * (1.0 - smoothstep(1500.0, 3500.0, c.w));
  vC = aCol;
}`,
  glowFS: `#version 300 es
precision mediump float;
in vec3 vC; in float vA;
out vec4 o;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(q, q);
  if (r2 > 1.0) discard;
  float core = exp(-r2 * 30.0), halo = exp(-r2 * 6.0) * 0.28 + (1.0 - r2) * 0.04;
  o = vec4((vC * (core * 1.4 + halo) + vec3(core * 0.6)) * vA, 1.0);
}`,
  skyVS: `#version 300 es
out vec2 vNdc;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
  vNdc = p; gl_Position = vec4(p, 0.9999, 1.0);
}`,
  skyFS: `#version 300 es
precision highp float;
in vec2 vNdc;
uniform mat4 uInvVP; uniform vec3 uCam, uSunDir, uZenith, uHorizon, uSunCol;
uniform float uNight;
out vec4 o;
float h3(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }
void main() {
  vec4 w = uInvVP * vec4(vNdc, 1.0, 1.0);
  vec3 d = normalize(w.xyz / w.w - uCam);
  vec3 col = mix(uHorizon, uZenith, pow(clamp(d.y, 0.0, 1.0), 0.55));
  if (d.y < 0.0) col = uHorizon * 0.93;
  float s = max(dot(d, uSunDir), 0.0);
  col += uSunCol * (pow(s, 900.0) * 3.0 + pow(s, 10.0) * 0.12);
  if (uNight > 0.0) col += vec3(0.11, 0.065, 0.035) * uNight * exp(-max(d.y, 0.0) * 9.0);   // 街明かりで地平線がぼんやり明るい
  if (uNight > 0.0 && d.y > 0.02) {   // 星
    vec3 q = floor(d * 380.0);
    float st = step(0.9975, h3(q)) * (0.4 + 0.6 * h3(q + 7.0)) * smoothstep(0.02, 0.25, d.y);
    col += vec3(st) * uNight;
  }
  o = vec4(col, 1.0);
}`,
};

const PIN_COLORS = {
  red: [230, 60, 50], orange: [245, 145, 40], yellow: [240, 205, 40], green: [60, 175, 90],
  blue: [50, 120, 230], purple: [150, 80, 210], white: [240, 240, 240],
};

// ======================================================================= ビューア本体
class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { antialias: true });
    if (!gl) throw new Error('このブラウザは WebGL2 に対応していません');
    this.gl = gl;
    this.aniso = gl.getExtension('EXT_texture_filter_anisotropic');
    this.progMain = this.program(SRC.mainVS, SRC.mainFS);
    this.progDepth = this.program(SRC.depthVS, SRC.depthFS);
    this.progSky = this.program(SRC.skyVS, SRC.skyFS);
    this.progGlow = this.program(SRC.glowVS, SRC.glowFS);
    this.t0 = performance.now();
    this.clocks = [];
    this.glow = null;
    this.skyVao = gl.createVertexArray();
    this.pins = [];
    this.pinsVisible = true;
    this.IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    this.buildPinGeometry();
    this.initShadow(4096);

    this.map = null;
    this.meshes = [];
    this.grounds = [];
    this.layerVisible = { 1: true, 2: false, 3: true, 4: true, 5: true, 6: true, 7: true, 8: true, 9: true, 10: true, 11: true, 12: true, ground: true, labels: true, bldgLabels: true };
    this.shadowsOn = true;
    this.windowsOn = true;
    this.hour = 14;
    this.night = false;   // 夜モード
    this.nightT = 0;      // 昼 → 夜の切り替え（0〜1 を滑らかに）
    {
      // ライトマップがない地図用: 光なし・地面の高さ 0
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 120]));
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      this.noLight = t;
    }
    this.selected = 0;
    this.shadowDirty = true;

    this.mode = 'orbit';
    this.orbit = { target: [0, 0, 0], yaw: 0, pitch: 0.6, dist: 400 };
    this.walk = { pos: [0, 1.6, 0], yaw: 0, pitch: 0 };
    this.keys = new Set();
    this.onFrame = null;
    this.last = performance.now();
    requestAnimationFrame(t => this.frame(t));
  }

  // ---------------------------------------------------------------- GL 補助
  program(vs, fs) {
    const gl = this.gl;
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    p.u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) {
      const info = gl.getActiveUniform(p, i);
      p.u[info.name] = gl.getUniformLocation(p, info.name);
    }
    return p;
  }

  initShadow(size) {
    const gl = this.gl;
    this.shadowSize = size;
    this.shadowTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, size, size);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
    this.shadowFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  buffer(target, data) {
    const gl = this.gl, b = gl.createBuffer();
    gl.bindBuffer(target, b);
    gl.bufferData(target, data, gl.STATIC_DRAW);
    return b;
  }

  disposeMap() {
    const gl = this.gl;
    for (const m of [...this.meshes, ...this.grounds]) {
      gl.deleteVertexArray(m.vao);
      m.bufs.forEach(b => gl.deleteBuffer(b));
    }
    for (const t of (this.textures || new Map()).values()) gl.deleteTexture(t);
    this.meshes = []; this.grounds = []; this.textures = new Map(); this.heightfields = [];
  }

  async loadTexture(t) {
    const gl = this.gl;
    const mime = { 1: 'image/jpeg', 2: 'image/png', 3: 'image/webp' }[t.format] || 'image/jpeg';
    const rgba = t.format === 2;
    const img = await createImageBitmap(new Blob([t.data], { type: mime }),
      rgba ? { premultiplyAlpha: 'none', colorSpaceConversion: 'none' } : undefined);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    if (rgba) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, img);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (this.aniso) gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT,
      Math.min(16, gl.getParameter(this.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
    img.close && img.close();
    return tex;
  }

  // ---------------------------------------------------------------- 地図読み込み
  async load(map, progress = () => {}) {
    const gl = this.gl;
    this.map = null;  // 読み込み中は描画しない
    this.disposeMap();
    this.selected = 0;
    // テクスチャ（JPEG / PNG / WebP）
    let k = 0;
    for (const [id, t] of map.textures) {
      progress(`テクスチャ展開中 ${++k}/${map.textures.size}`);
      this.textures.set(id, await this.loadTexture(t));
    }
    // 夜の光のライトマップ
    const nm = map.meta && map.meta.night;
    this.glow = null;
    if (nm && nm.glow && nm.glow.length) {
      const g = nm.glow, n = g.length / 8, a = new Float32Array(n * 8);
      for (let i = 0; i < n; i++) {
        const o = i * 8;
        a.set([g[o], g[o + 2], -g[o + 1], g[o + 3] / 255, g[o + 4] / 255, g[o + 5] / 255, g[o + 6], g[o + 7]], o);
      }
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      this.buffer(gl.ARRAY_BUFFER, a);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
      gl.bindVertexArray(null);
      this.glow = { vao, count: n };
    }
    this.noWin = (nm && nm.no_windows) || [];
    this.clocks = [];
    for (const mk of (nm && nm.marks) || []) if (mk.type === 'clock') this.clocks.push(this.makeClock(mk));
    this.lightTex = nm ? this.textures.get(nm.lightmap) : null;
    this.lightB = nm ? nm.bounds : null;
    this.lightG = nm ? [nm.ground_offset || 30, nm.ground_scale || 4] : null;
    if (this.lightTex) {
      gl.bindTexture(gl.TEXTURE_2D, this.lightTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);   // 高さを混ぜないようミップマップなし
    }
    // ENU (x東, y北, z上) → GL (x, y上, -z北)
    const toGL = (src, n) => {
      const o = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) { o[i * 3] = src[i * 3]; o[i * 3 + 1] = src[i * 3 + 2]; o[i * 3 + 2] = -src[i * 3 + 1]; }
      return o;
    };
    let bmin = [Infinity, Infinity, Infinity], bmax = [-Infinity, -Infinity, -Infinity];
    let terrainExtent = 0;
    for (const m of map.meshes) {
      const pos = toGL(m.positions, m.count);
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const bufs = [];
      const attr = (loc, data, size, type = gl.FLOAT, normalized = false) => {
        bufs.push(this.buffer(gl.ARRAY_BUFFER, data));
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, size, type, normalized, 0, 0);
      };
      attr(0, pos, 3);
      if (m.normals) attr(1, toGL(m.normals, m.count), 3);
      if (m.colors) attr(2, m.colors, 4, gl.UNSIGNED_BYTE, true);
      if (m.uvs) attr(3, m.uvs, 2);
      if (m.features) attr(4, Float32Array.from(m.features), 1);
      bufs.push(this.buffer(gl.ELEMENT_ARRAY_BUFFER, m.indices));
      gl.bindVertexArray(null);
      for (let i = 0; i < pos.length; i += 3) {
        if (m.layer === 7) { terrainExtent = Math.max(terrainExtent, Math.abs(pos[i]), Math.abs(pos[i + 2])); continue; }
        for (let k = 0; k < 3; k++) { bmin[k] = Math.min(bmin[k], pos[i + k]); bmax[k] = Math.max(bmax[k], pos[i + k]); }
      }
      this.meshes.push({
        name: m.name, layer: m.layer, vao, bufs, count: m.indices.length,
        tex: m.texture ? this.textures.get(m.texture) : null,
        has: { n: !!m.normals, c: !!m.colors, uv: !!m.uvs, f: !!m.features },
        ray: (() => {
          const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
          for (let i = 0; i < pos.length; i += 3) for (let k = 0; k < 3; k++) {
            if (pos[i + k] < mn[k]) mn[k] = pos[i + k];
            if (pos[i + k] > mx[k]) mx[k] = pos[i + k];
          }
          return { pos, idx: m.indices, feat: m.features || null, min: mn, max: mx };
        })(),
      });
    }
    // 不透明メッシュ → 地表に重ねる道路・横断歩道 の順に描く
    const ov = l => l === 2 || l === 3 || l === 8 || l === 12;
    this.meshes.sort((a, b) => ov(a.layer) - ov(b.layer));
    this.hasTerrain = this.meshes.some(m => m.layer === 7);
    this.heightfields = map.heightfields || [];
    // v1.0 形式の平面地表（地形メッシュがあれば使わない）
    if (!this.hasTerrain) {
      const grounds = [...map.grounds].sort((a, b) => a.elevation - b.elevation);
      for (const g of grounds) {
        const tex = this.textures.get(g.texture);
        if (!tex) continue;
        const [x0, y0, x1, y1] = g.bounds, e = g.elevation;
        const pos = new Float32Array([x0, e, -y1, x1, e, -y1, x1, e, -y0, x0, e, -y0]);
        const uv = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const bufs = [this.buffer(gl.ARRAY_BUFFER, pos)];
        gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
        bufs.push(this.buffer(gl.ARRAY_BUFFER, uv));
        gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);
        bufs.push(this.buffer(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array([0, 2, 1, 0, 3, 2])));
        gl.bindVertexArray(null);
        this.grounds.push({ vao, bufs, tex, count: 6, size: Math.max(x1 - x0, y1 - y0) });
      }
    }
    if (!isFinite(bmin[0])) { bmin = [-200, 0, -200]; bmax = [200, 50, 200]; }
    // 影の範囲は META.bounds（地図の対象範囲）を優先。範囲外まで伸びる道路などで解像度が落ちないように
    const b = map.meta.bounds;
    if (b && b.length === 4) { bmin = [b[0], bmin[1], -b[3]]; bmax = [b[2], bmax[1], -b[1]]; }
    this.sceneCenter = [(bmin[0] + bmax[0]) / 2, this.heightAt((bmin[0] + bmax[0]) / 2, -(bmin[2] + bmax[2]) / 2), (bmin[2] + bmax[2]) / 2];
    this.sceneRadius = Math.hypot(bmax[0] - bmin[0], bmax[2] - bmin[2]) / 2 + 40;
    this.groundExtent = Math.max(this.sceneRadius, terrainExtent, ...this.grounds.map(g => g.size / 2));
    this.featById = new Map(map.features.map(f => [f.id, f]));
    {
      // 建物ごとの情報テクスチャ（R: 夜の分類, G: 高さ / 1.5 m）
      let n = 1;
      for (const f of map.features) n = Math.max(n, f.id + 1);
      const rows = Math.ceil(n / 1024), a = new Uint8Array(rows * 1024 * 4);
      for (const f of map.features) {
        const o = f.id * 4;
        a[o] = f.light || 0; a[o + 1] = Math.min(255, Math.floor((+f.height || 0) / 1.5)); a[o + 3] = 255;
      }
      if (this.featTex) gl.deleteTexture(this.featTex);
      this.featTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.featTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1024, rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, a);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    }
    this.shadowDirty = true;
    this.map = map;
    this.home();
  }

  // 地表の高さ（ENU x, y → ローカル z）。標高格子がなければ 0
  heightAt(x, y) {
    for (const hf of this.heightfields || []) {
      const [x0, y0, x1, y1] = hf.bounds;
      if (x < x0 || x > x1 || y < y0 || y > y1) continue;
      const fx = Math.min((x - x0) / (x1 - x0) * (hf.nx - 1), hf.nx - 1.001);
      const fy = Math.min((y - y0) / (y1 - y0) * (hf.ny - 1), hf.ny - 1.001);
      const c = Math.floor(fx), r = Math.floor(fy), tx = fx - c, ty = fy - r, h = hf.h, n = hf.nx;
      return h[r * n + c] * (1 - tx) * (1 - ty) + h[r * n + c + 1] * tx * (1 - ty)
        + h[(r + 1) * n + c] * (1 - tx) * ty + h[(r + 1) * n + c + 1] * tx * ty;
    }
    // 範囲外は最寄りの端
    const hf = (this.heightfields || [])[0];
    if (!hf) return 0;
    const [x0, y0, x1, y1] = hf.bounds;
    return this.heightAt(Math.min(Math.max(x, x0), x1), Math.min(Math.max(y, y0), y1));
  }

  home() {
    const c = (this.map && this.map.meta.camera) || {};
    const t = c.target || [0, 0, 0];
    this.orbit = {
      target: [t[0], t[2] || 0, -t[1]],
      yaw: (c.yaw ?? -35) * Math.PI / 180, pitch: (c.pitch ?? 40) * Math.PI / 180, dist: c.distance ?? 450,
    };
    this.setMode('orbit');
  }

  setMode(mode) {
    if (mode === 'walk' && this.mode !== 'walk') {
      const t = this.orbit.target;
      this.walk = { pos: [t[0], 1.6, t[2]], yaw: this.orbit.yaw, pitch: 0.05 };
    } else if (mode === 'orbit' && this.mode === 'walk') {
      const w = this.walk;
      const f = [-Math.sin(w.yaw), 0, -Math.cos(w.yaw)];
      this.orbit.target = [w.pos[0] + f[0] * 60, 0, w.pos[2] + f[2] * 60];
      this.orbit.yaw = w.yaw; this.orbit.pitch = 0.5; this.orbit.dist = 160;
    }
    this.mode = mode;
  }

  flyTo(enu, dist = 140) {
    this.orbit.target = [enu[0], 0, -enu[1]];
    this.orbit.dist = dist;
    this.orbit.pitch = Math.max(this.orbit.pitch, 0.45);
    this.setMode('orbit');
  }

  // ---------------------------------------------------------------- カメラ
  camera() {
    const aspect = this.canvas.width / this.canvas.height;
    let eye, center, fov, near;
    // 地形に沿わせる（注視点は地表、歩行時の目線は地表 + 1.6 m）
    this.orbit.target[1] = this.heightAt(this.orbit.target[0], -this.orbit.target[2]);
    this.walk.pos[1] = this.heightAt(this.walk.pos[0], -this.walk.pos[2]) + 1.6;
    if (this.mode === 'orbit') {
      const o = this.orbit;
      const back = [Math.sin(o.yaw) * Math.cos(o.pitch), Math.sin(o.pitch), Math.cos(o.yaw) * Math.cos(o.pitch)];
      eye = V.add(o.target, V.scale(back, o.dist));
      center = o.target; fov = 50; near = Math.max(0.5, o.dist * 0.01);
    } else {
      const w = this.walk;
      const look = [-Math.sin(w.yaw) * Math.cos(w.pitch), Math.sin(w.pitch), -Math.cos(w.yaw) * Math.cos(w.pitch)];
      eye = w.pos; center = V.add(eye, look); fov = 72; near = 0.15;
    }
    const far = Math.max(6000, this.groundExtent * 4);
    const view = M4.lookAt(eye, center, [0, 1, 0]);
    const proj = M4.perspective(fov * Math.PI / 180, aspect, near, far);
    this.fovRad = fov * Math.PI / 180;
    const vp = M4.mul(proj, view);
    return { eye, vp, invVP: M4.invert(vp) };
  }

  sun() {
    const day = this.sunDay();
    const k = this.nightT || 0;
    if (k <= 0) return day;
    const el = 38 * Math.PI / 180, az = 205 * Math.PI / 180;
    const moon = {
      dir: V.norm([Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)]),
      col: [0.55, 0.6, 0.75], amb: [0.05, 0.06, 0.1],
      zenith: [0.01, 0.015, 0.045], horizon: [0.09, 0.085, 0.11],   // 地平線は街明かりでほんのり明るい
    };
    const mix = (a, b) => a.map((v, i) => v + (b[i] - v) * k);
    return { dir: k > 0.5 ? moon.dir : day.dir, col: mix(day.col, moon.col), amb: mix(day.amb, moon.amb),
      zenith: mix(day.zenith, moon.zenith), horizon: mix(day.horizon, moon.horizon) };
  }

  sunDay() {
    const t = (this.hour - 6) / 12;                       // 0 = 日の出, 1 = 日没
    const el = Math.max(Math.sin(Math.PI * t), 0.02) * 72 * Math.PI / 180;
    const az = (90 + 180 * t) * Math.PI / 180;            // 東 → 南 → 西
    const e = Math.sin(az) * Math.cos(el), n = Math.cos(az) * Math.cos(el), u = Math.sin(el);
    const dir = V.norm([e, u, -n]);
    const warm = 1 - Math.min(u * 2.2, 1);
    return {
      dir,
      col: [1.0 * 0.95, (0.93 - warm * 0.25) * 0.95, (0.85 - warm * 0.45) * 0.95],
      amb: [0.42 + warm * 0.05, 0.45 - warm * 0.03, 0.52 - warm * 0.1],
      zenith: [0.22 - warm * 0.08, 0.45 - warm * 0.15, 0.80 - warm * 0.2],
      horizon: [0.72 + warm * 0.2, 0.80 - warm * 0.05, 0.88 - warm * 0.25],
    };
  }

  // ---------------------------------------------------------------- 描画
  renderShadow(sun) {
    const gl = this.gl, R = this.sceneRadius, c = this.sceneCenter;
    const eye = V.add(c, V.scale(sun.dir, R * 2));
    const up = Math.abs(sun.dir[1]) > 0.99 ? [0, 0, 1] : [0, 1, 0];
    this.lightVP = M4.mul(M4.ortho(-R, R, -R, R, 1, R * 4), M4.lookAt(eye, c, up));
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.viewport(0, 0, this.shadowSize, this.shadowSize);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1.5, 3);
    gl.useProgram(this.progDepth);
    gl.uniformMatrix4fv(this.progDepth.u.uLightVP, false, this.lightVP);
    for (const m of this.meshes) {
      if (!this.layerVisible[m.layer] || m.layer === 2 || m.layer === 3 || m.layer === 7 || m.layer === 8 || m.layer === 12) continue;
      gl.bindVertexArray(m.vao);
      gl.drawElements(gl.TRIANGLES, m.count, gl.UNSIGNED_INT, 0);
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.shadowDirty = false;
  }

  frame(now) {
    requestAnimationFrame(t => this.frame(t));  // 例外が起きても描画ループを止めない
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    this.updateWalk(dt);
    const goal = this.night ? 1 : 0;
    if (this.nightT !== goal) {
      const before = this.nightT > 0.5;
      this.nightT = Math.abs(goal - this.nightT) < 0.02 ? goal : this.nightT + (goal - this.nightT) * Math.min(dt * 4, 1);
      if ((this.nightT > 0.5) !== before) this.shadowDirty = true;
    }
    this.resize();
    const gl = this.gl;
    const sun = this.sun();
    if (this.map && this.shadowDirty) this.renderShadow(sun);
    const cam = this.camera();
    this.cam = cam;

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(...sun.horizon, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.CULL_FACE);

    // 空
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(this.progSky);
    const su = this.progSky.u;
    gl.uniformMatrix4fv(su.uInvVP, false, cam.invVP);
    gl.uniform3fv(su.uCam, cam.eye); gl.uniform3fv(su.uSunDir, sun.dir);
    gl.uniform3fv(su.uZenith, sun.zenith); gl.uniform3fv(su.uHorizon, sun.horizon); gl.uniform3fv(su.uSunCol, sun.col);
    gl.uniform1f(su.uNight, this.nightT || 0);
    gl.bindVertexArray(this.skyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.enable(gl.DEPTH_TEST);

    if (this.map) {
      const p = this.progMain, u = p.u;
      gl.useProgram(p);
      gl.uniformMatrix4fv(u.uVP, false, cam.vp);
      gl.uniformMatrix4fv(u.uLightVP, false, this.lightVP);
      gl.uniformMatrix4fv(u.uModel, false, this.IDENTITY);
      gl.uniform4f(u.uTint, 0, 0, 0, 0);
      gl.uniform3fv(u.uSunDir, sun.dir); gl.uniform3fv(u.uSunCol, sun.col); gl.uniform3fv(u.uAmb, sun.amb);
      gl.uniform1f(u.uNight, this.nightT || 0);
      { const nw = this.noWin || []; gl.uniform4f(u.uNoWin, nw[0] || -9, nw[1] || -9, nw[2] || -9, nw[3] || -9); }
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.lightTex || this.noLight);
      gl.uniform1i(u.uLightMap, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.featTex || this.noLight);
      gl.uniform1i(u.uFeatTex, 3);
      gl.uniform1f(u.uTime, (performance.now() - this.t0) / 1000);
      gl.uniform4fv(u.uLightB, this.lightB || [0, 0, 1, 1]);
      gl.uniform2fv(u.uGround, this.lightG || [30, 4]);
      gl.uniform3fv(u.uHorizon, sun.horizon); gl.uniform3fv(u.uCam, cam.eye);
      gl.uniform1i(u.uShadowOn, this.shadowsOn ? 1 : 0);
      gl.uniform1i(u.uWindows, this.windowsOn ? 1 : 0);
      gl.uniform1f(u.uSel, this.selected);
      gl.uniform1f(u.uFog, 1 / (this.groundExtent * 1.6));
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
      gl.uniform1i(u.uShadow, 1); gl.uniform1i(u.uTex, 0);

      // 地表
      if (this.layerVisible.ground) {
        gl.uniform1i(u.uMode, 1);
        gl.vertexAttrib3f(1, 0, 1, 0); gl.vertexAttrib4f(2, 1, 1, 1, 1); gl.vertexAttrib1f(4, 0);
        gl.activeTexture(gl.TEXTURE0);
        for (const g of this.grounds) {
          gl.bindTexture(gl.TEXTURE_2D, g.tex);
          gl.bindVertexArray(g.vao);
          gl.drawElements(gl.TRIANGLES, g.count, gl.UNSIGNED_INT, 0);
        }
      }
      // メッシュ
      gl.uniform1i(u.uMode, 0);
      for (const m of this.meshes) {
        if (!this.layerVisible[m.layer]) continue;
        const overlay = m.layer === 2 || m.layer === 3 || m.layer === 8 || m.layer === 12;
        if (overlay) { gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(-1, m.layer === 2 || m.layer === 12 ? -4 : -8); }
        if (!m.has.n) gl.vertexAttrib3f(1, 0, 1, 0);
        if (!m.has.c) gl.vertexAttrib4f(2, 0.8, 0.8, 0.8, 1);
        if (!m.has.uv) gl.vertexAttrib2f(3, -1, -1);
        if (!m.has.f) gl.vertexAttrib1f(4, 0);
        if (m.layer === 7 && !this.layerVisible.ground) continue;
        if (m.name === 'ライトアップ' && (this.nightT || 0) < 0.05) continue;   // ライトアップは夜だけ
        gl.uniform1i(u.uMode, m.tex ? (m.layer === 7 ? 1 : m.layer === 10 ? 3 : m.layer === 12 ? 4 : 2) : (m.layer === 4 || m.layer === 5 ? 5 : 0));
        if (m.tex) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, m.tex); }
        gl.bindVertexArray(m.vao);
        gl.drawElements(gl.TRIANGLES, m.count, gl.UNSIGNED_INT, 0);
        if (overlay) gl.disable(gl.POLYGON_OFFSET_FILL);
      }
      // 電光時計
      if (this.clocks.length && this.layerVisible[11]) {
        gl.uniform1i(u.uMode, 3);
        gl.vertexAttrib4f(2, 1, 1, 1, 1); gl.vertexAttrib1f(4, 0);
        gl.activeTexture(gl.TEXTURE0);
        for (const c of this.clocks) {
          this.updateClock(c);
          gl.bindTexture(gl.TEXTURE_2D, c.tex);
          gl.bindVertexArray(c.vao);
          gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_INT, 0);
        }
      }
      gl.bindVertexArray(null);
      // 夜の光のにじみ（街灯・車のライト・ライトアップ・航空障害灯）
      if (this.glow && (this.nightT || 0) > 0.01 && this.layerVisible[11]) {
        const gp = this.progGlow, gu = gp.u;
        gl.useProgram(gp);
        gl.uniformMatrix4fv(gu.uVP, false, cam.vp);
        gl.uniform1f(gu.uPx, this.canvas.height / (2 * Math.tan((this.fovRad || 1) / 2)));
        gl.uniform1f(gu.uTime, (performance.now() - this.t0) / 1000);
        gl.uniform1f(gu.uNight, this.nightT);
        gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.depthMask(false);
        gl.bindVertexArray(this.glow.vao);
        gl.drawArrays(gl.POINTS, 0, this.glow.count);
        gl.bindVertexArray(null);
        gl.depthMask(true); gl.disable(gl.BLEND);
      }
    }
    // ピン
    if (this.map && this.pinsVisible && this.pins.length) {
      const p = this.progMain, u = p.u;
      gl.useProgram(p);
      gl.uniform1i(u.uMode, 0);
      gl.uniform1f(u.uSel, 0);
      gl.vertexAttrib2f(3, -1, -1); gl.vertexAttrib1f(4, 0); gl.vertexAttrib4f(2, 1, 1, 1, 1);
      gl.bindVertexArray(this.pinGeo.vao);
      for (const pin of this.pins) {
        const s = this.pinScale(pin.pos);
        const m = new Float32Array([s, 0, 0, 0, 0, s, 0, 0, 0, 0, s, 0, pin.pos[0], pin.pos[2], -pin.pos[1], 1]);
        gl.uniformMatrix4fv(u.uModel, false, m);
        const c = PIN_COLORS[pin.color] || PIN_COLORS.red;
        gl.uniform4f(u.uTint, c[0] / 255, c[1] / 255, c[2] / 255, 1);
        gl.drawElements(gl.TRIANGLES, this.pinGeo.count, gl.UNSIGNED_INT, 0);
      }
      gl.uniformMatrix4fv(u.uModel, false, this.IDENTITY);
      gl.uniform4f(u.uTint, 0, 0, 0, 0);
      gl.bindVertexArray(null);
    }
    if (this.onFrame) this.onFrame(cam);
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(this.canvas.clientWidth * dpr), h = Math.round(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
  }

  updateWalk(dt) {
    if (this.mode !== 'walk') return;
    const k = this.keys;
    let f = 0, s = 0;
    if (k.has('KeyW') || k.has('ArrowUp')) f += 1;
    if (k.has('KeyS') || k.has('ArrowDown')) f -= 1;
    if (k.has('KeyD') || k.has('ArrowRight')) s += 1;
    if (k.has('KeyA') || k.has('ArrowLeft')) s -= 1;
    if (!f && !s) return;
    const speed = (k.has('ShiftLeft') || k.has('ShiftRight') ? 16 : 5) * dt;
    const y = this.walk.yaw;
    const fw = [-Math.sin(y), -Math.cos(y)], rt = [Math.cos(y), -Math.sin(y)];
    const len = Math.hypot(f, s);
    this.walk.pos[0] += (fw[0] * f + rt[0] * s) / len * speed;
    this.walk.pos[2] += (fw[1] * f + rt[1] * s) / len * speed;
  }

  // ---------------------------------------------------------------- 入力
  rotate(dx, dy) {
    if (this.mode === 'orbit') {
      this.orbit.yaw -= dx * 0.005;
      this.orbit.pitch = Math.min(Math.max(this.orbit.pitch + dy * 0.005, 0.05), 1.55);
    } else {
      this.walk.yaw += dx * 0.004;
      this.walk.pitch = Math.min(Math.max(this.walk.pitch + dy * 0.004, -1.45), 1.45);
    }
  }
  pan(dx, dy) {
    if (this.mode !== 'orbit') return;
    const o = this.orbit, s = o.dist * 0.0016;
    const rt = [Math.cos(o.yaw), -Math.sin(o.yaw)], fw = [-Math.sin(o.yaw), -Math.cos(o.yaw)];
    o.target[0] += (-rt[0] * dx + fw[0] * dy) * s;
    o.target[2] += (-rt[1] * dx + fw[1] * dy) * s;
  }
  zoom(delta) {
    if (this.mode === 'orbit') {
      this.orbit.dist = Math.min(Math.max(this.orbit.dist * Math.exp(delta * 0.0012), 15), this.groundExtent * 2.5);
    } else {
      const y = this.walk.yaw, d = -delta * 0.02;
      this.walk.pos[0] += -Math.sin(y) * d; this.walk.pos[2] += -Math.cos(y) * d;
    }
  }

  // 画面座標 → 当たった面（CPU レイキャスト）。{ t, point: ENU [x,y,z], fid } または null
  raycast(px, py) {
    if (!this.cam) return null;
    const r = this.canvas.getBoundingClientRect();
    const nx = (px - r.left) / r.width * 2 - 1, ny = 1 - (py - r.top) / r.height * 2;
    const a = M4.xform(this.cam.invVP, [nx, ny, -1]), b = M4.xform(this.cam.invVP, [nx, ny, 1]);
    const o = a.slice(0, 3), d = V.norm(V.sub(b.slice(0, 3), o));
    let best = Infinity, hit = 0;
    for (const m of this.meshes) {
      if (!m.ray || !this.layerVisible[m.layer]) continue;
      if (m.layer === 7 && !this.layerVisible.ground) continue;
      // 境界箱で先に除外
      const { min, max } = m.ray;
      let t0 = 0, t1 = best;
      for (let k = 0; k < 3; k++) {
        const inv = 1 / (d[k] || 1e-12);
        let ta = (min[k] - o[k]) * inv, tb = (max[k] - o[k]) * inv;
        if (ta > tb) [ta, tb] = [tb, ta];
        t0 = Math.max(t0, ta); t1 = Math.min(t1, tb);
      }
      if (t0 > t1) continue;
      const { pos: P, idx: I, feat: F } = m.ray;
      for (let i = 0; i < I.length; i += 3) {
        const i0 = I[i] * 3, i1 = I[i + 1] * 3, i2 = I[i + 2] * 3;
        const e1x = P[i1] - P[i0], e1y = P[i1 + 1] - P[i0 + 1], e1z = P[i1 + 2] - P[i0 + 2];
        const e2x = P[i2] - P[i0], e2y = P[i2 + 1] - P[i0 + 1], e2z = P[i2 + 2] - P[i0 + 2];
        const px_ = d[1] * e2z - d[2] * e2y, py_ = d[2] * e2x - d[0] * e2z, pz_ = d[0] * e2y - d[1] * e2x;
        const det = e1x * px_ + e1y * py_ + e1z * pz_;
        if (Math.abs(det) < 1e-9) continue;
        const inv = 1 / det;
        const tx = o[0] - P[i0], ty = o[1] - P[i0 + 1], tz = o[2] - P[i0 + 2];
        const u = (tx * px_ + ty * py_ + tz * pz_) * inv;
        if (u < 0 || u > 1) continue;
        const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
        const v = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
        if (v < 0 || u + v > 1) continue;
        const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
        if (t > 0 && t < best) { best = t; hit = F ? F[I[i]] : 0; }
      }
    }
    if (!isFinite(best)) return null;
    const g = V.add(o, V.scale(d, best));
    return { t: best, point: [g[0], -g[2], g[1]], fid: hit };
  }

  pick(px, py) {
    const h = this.raycast(px, py);
    return h ? h.fid : 0;
  }

  // ピンの大きさ（m）: 遠くからでも見えるよう、カメラからの距離に応じて拡大
  pinScale(enu) {
    if (!this.cam) return 6;
    const e = this.cam.eye;
    const dist = Math.hypot(enu[0] - e[0], enu[2] - e[1], -enu[1] - e[2]);
    return Math.min(Math.max(dist * 0.05, 3), 60);
  }

  // 電光時計（現在時刻を表示する光るパネル）
  makeClock(mk) {
    const gl = this.gl;
    const [cx, cy, cz] = mk.center, [nx, ny] = mk.normal, w = mk.width / 2, h = mk.height / 2;
    const rx = -ny, ry = nx;   // 時計を正面から見たときの右方向
    const P = [[cx - rx * w, cy - ry * w, cz - h], [cx + rx * w, cy + ry * w, cz - h],
      [cx + rx * w, cy + ry * w, cz + h], [cx - rx * w, cy - ry * w, cz + h]];
    const pos = new Float32Array(P.flatMap(p => [p[0], p[2], -p[1]]));
    const nor = new Float32Array([0, 1, 2, 3].flatMap(() => [nx, 0, -ny]));
    const uv = new Float32Array([0, 1, 1, 1, 1, 0, 0, 0]);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    this.buffer(gl.ARRAY_BUFFER, pos); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    this.buffer(gl.ARRAY_BUFFER, nor); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    this.buffer(gl.ARRAY_BUFFER, uv); gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);
    this.buffer(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array([0, 1, 2, 0, 2, 3]));
    gl.bindVertexArray(null);
    const canvas = document.createElement('canvas');
    canvas.width = 512; canvas.height = Math.round(512 * mk.height / mk.width);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return { vao, tex, canvas, shown: '' };
  }

  updateClock(c) {
    const d = new Date();
    const txt = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
    if (c.shown === txt) return;
    c.shown = txt;
    const g = c.canvas.getContext('2d'), W = c.canvas.width, H = c.canvas.height;
    g.fillStyle = '#0b0d10'; g.fillRect(0, 0, W, H);
    g.strokeStyle = '#3a3f46'; g.lineWidth = 8; g.strokeRect(4, 4, W - 8, H - 8);
    g.font = `bold ${Math.round(H * 0.78)}px "Consolas", "Courier New", monospace`;
    g.textAlign = 'center'; g.textBaseline = 'middle';
    g.shadowColor = 'rgba(255,255,255,0.8)'; g.shadowBlur = 12;
    g.fillStyle = '#f4f7ff';
    g.fillText(txt, W / 2, H / 2 + H * 0.04);
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, c.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, c.canvas);
  }

  buildPinGeometry() {
    const gl = this.gl, pos = [], nor = [], idx = [];
    const add = (p, n) => { pos.push(...p); nor.push(...n); return pos.length / 3 - 1; };
    // 針（細い六角柱 0 → 0.72）
    const r = 0.035;
    for (let k = 0; k < 6; k++) {
      const a1 = k * Math.PI / 3, a2 = (k + 1) * Math.PI / 3, am = (a1 + a2) / 2;
      const n = [Math.cos(am), 0, Math.sin(am)];
      const v = [[r * Math.cos(a1), 0, r * Math.sin(a1)], [r * Math.cos(a2), 0, r * Math.sin(a2)],
        [r * Math.cos(a2), 0.72, r * Math.sin(a2)], [r * Math.cos(a1), 0.72, r * Math.sin(a1)]].map(p => add(p, n));
      idx.push(v[0], v[1], v[2], v[0], v[2], v[3]);
    }
    // 頭（球 中心 0.84, 半径 0.16）
    const R = 0.16, cy = 0.84, S = 12, T = 8, base = pos.length / 3;
    for (let i = 0; i <= T; i++) for (let j = 0; j <= S; j++) {
      const th = i / T * Math.PI, ph = j / S * Math.PI * 2;
      const n = [Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph)];
      add([n[0] * R, cy + n[1] * R, n[2] * R], n);
    }
    for (let i = 0; i < T; i++) for (let j = 0; j < S; j++) {
      const a = base + i * (S + 1) + j, b = a + S + 1;
      idx.push(a, b, a + 1, a + 1, b, b + 1);
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    this.buffer(gl.ARRAY_BUFFER, new Float32Array(pos));
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    this.buffer(gl.ARRAY_BUFFER, new Float32Array(nor));
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    this.buffer(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx));
    gl.bindVertexArray(null);
    this.pinGeo = { vao, count: idx.length };
  }

  project(enu) {
    const p = M4.xform(this.cam.vp, [enu[0], enu[2], -enu[1]]);
    return p;  // [ndcX, ndcY, ndcZ, w]
  }

  enuToLatLon(x, y) {
    const o = this.map.origin, R = 6378137;
    return [o.lat + y / (R * Math.PI / 180), o.lon + x / (Math.cos(o.lat * Math.PI / 180) * R * Math.PI / 180)];
  }
}

// ======================================================================= UI
(() => {
  const $ = id => document.getElementById(id);
  const canvas = $('gl');
  let viewer;
  try {
    viewer = new Viewer(canvas);
  } catch (e) {
    $('welcome').querySelector('p').textContent = 'エラー: ' + e.message;
    return;
  }
  window.viewer = viewer;

  const LAYER_LABELS = { 1: '建物', 2: '道路（ベクタ）', 3: '横断歩道', 4: '水域', 5: '街路樹', 6: '高架橋・高架線', 7: '地形＋航空写真', 8: '路面標示（写真から読取）', 9: '車両（写真から立体化）', 10: '看板（店名から生成）', 11: '街灯・夜の明かり', 12: '街路（車道・歩道・公園）' };
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  async function openBuffer(buf, name) {
    $('loading').classList.add('show');
    $('loadingMsg').textContent = `読み込み中… ${name}`;
    try {
      const t0 = performance.now();
      const map = await TM3D.parse(buf);
      await viewer.load(map, msg => { $('loadingMsg').textContent = msg; });
      current = { buf, name };
      setupUI(map, name);
      loadPins(map);
      console.info(`TM3D 読み込み ${(performance.now() - t0).toFixed(0)} ms`, map);
    } catch (e) {
      alert('読み込みに失敗しました: ' + e.message);
      console.error(e);
    } finally {
      $('loading').classList.remove('show');
    }
  }

  function setupUI(map, fname) {
    $('welcome').style.display = 'none';
    $('controls').style.display = '';
    $('status').style.display = '';
    $('mapname').textContent = `${map.meta.name || '(無題)'} — ${fname} (v${map.version})`;
    $('attr').textContent = '出典: ' + (map.meta.attribution || []).join(' / ');
    $('info').style.display = 'none';

    // レイヤー
    const box = $('layers');
    box.innerHTML = '';
    const addChk = (key, label) => {
      const l = document.createElement('label');
      l.className = 'chk';
      l.innerHTML = `<input type="checkbox" ${viewer.layerVisible[key] ? 'checked' : ''}> ${esc(label)}`;
      l.querySelector('input').onchange = e => {
        viewer.layerVisible[key] = e.target.checked;
        viewer.shadowDirty = true;
        if (key === 'bldgLabels') try { localStorage.setItem('tm3d:bldgLabels', e.target.checked ? '1' : '0'); } catch (err) { /* 無視 */ }
      };
      box.appendChild(l);
    };
    if (!map.meshes.some(m => m.layer === 7)) addChk('ground', `航空写真（地表 ${map.grounds.length} 面）`);
    const seen = new Set();
    for (const m of map.meshes) {
      if (seen.has(m.layer)) continue;
      seen.add(m.layer);
      const tris = map.meshes.filter(x => x.layer === m.layer).reduce((s, x) => s + x.indices.length / 3, 0);
      addChk(m.layer, `${LAYER_LABELS[m.layer] || m.name}（${Math.round(tris).toLocaleString()} 面）`);
    }
    const nB = map.pois.filter(p => p.kind === 'building').length;
    try { viewer.layerVisible.bldgLabels = localStorage.getItem('tm3d:bldgLabels') !== '0'; } catch (e) { /* 無視 */ }
    if (nB) addChk('bldgLabels', `建物名の表示（${nB} 件）`);
    if (map.pois.length - nB) addChk('labels', `地名・駅などの表示（${map.pois.length - nB} 件）`);
    syncBldgChk = () => {
      for (const l of box.querySelectorAll('label')) if (l.textContent.includes('建物名の表示')) l.querySelector('input').checked = viewer.layerVisible.bldgLabels;
    };

    // POI
    const sel = $('poiSelect');
    sel.innerHTML = '<option value="">— 地点へ移動 —</option>';
    const order = p => (p.kind === 'building' ? 1 : 0);
    [...map.pois].map((p, i) => ({ p, i })).sort((a, b) => order(a.p) - order(b.p))
      .forEach(({ p, i }) => {
        const o = document.createElement('option');
        o.value = i; o.textContent = (p.kind === 'building' ? '🏢 ' : p.kind === 'station' ? '🚉 ' : '📍 ') + p.name;
        sel.appendChild(o);
      });

    // ラベル DOM
    const lbl = $('labels');
    lbl.innerHTML = '';
    pinEls.clear();
    labelEls = map.pois.map(p => {
      const d = document.createElement('div');
      d.className = 'lbl ' + p.kind;
      d.textContent = p.name;
      d.style.display = 'none';
      lbl.appendChild(d);
      return d;
    });
  }

  let labelEls = [];
  let syncBldgChk = () => {};
  function toggleBldgLabels() {
    viewer.layerVisible.bldgLabels = !viewer.layerVisible.bldgLabels;
    try { localStorage.setItem('tm3d:bldgLabels', viewer.layerVisible.bldgLabels ? '1' : '0'); } catch (e) { /* 無視 */ }
    syncBldgChk();
  }
  const pinEls = new Map();
  function updatePinLabels(W, H) {
    const seen = new Set();
    for (const pin of viewer.pins) {
      seen.add(pin.id);
      let el = pinEls.get(pin.id);
      if (!el) {
        el = document.createElement('div');
        el.className = 'pinlbl';
        el.onclick = () => openPinDialog(pin);
        $('labels').appendChild(el);
        pinEls.set(pin.id, el);
      }
      const c = PIN_COLORS[pin.color] || PIN_COLORS.red;
      el.style.setProperty('--pc', `rgb(${c.join(',')})`);
      const html = esc(pin.name) + (pin.note ? `<small>${esc(pin.note).replace(/\n/g, '<br>')}</small>` : '');
      if (el._html !== html) { el.innerHTML = html; el._html = html; }
      const s = viewer.pinScale(pin.pos);
      const q = viewer.project([pin.pos[0], pin.pos[1], pin.pos[2] + s * 1.02]);
      if (!viewer.pinsVisible || q[3] <= 0 || Math.abs(q[0]) > 1.2 || Math.abs(q[1]) > 1.2) { el.style.display = 'none'; continue; }
      el.style.display = '';
      el.style.left = (q[0] * 0.5 + 0.5) * W + 'px';
      el.style.top = ((0.5 - q[1] * 0.5) * H - 4) + 'px';
      el.style.zIndex = String(1000 - Math.round(Math.min(q[3], 999)));
    }
    for (const [id, el] of pinEls) if (!seen.has(id)) { el.remove(); pinEls.delete(id); }
  }
  viewer.onFrame = cam => {
    // コンパス
    const yaw = viewer.mode === 'orbit' ? viewer.orbit.yaw : viewer.walk.yaw;
    $('needle').style.transform = `rotate(${yaw * 180 / Math.PI}deg)`;
    if (!viewer.map) return;
    // 座標表示
    const t = viewer.mode === 'orbit' ? viewer.orbit.target : viewer.walk.pos;
    const [lat, lon] = viewer.enuToLatLon(t[0], -t[2]);
    $('coords').textContent = `${viewer.mode === 'orbit' ? '注視点' : '現在地'}: ${lat.toFixed(6)}, ${lon.toFixed(6)}` +
      (viewer.mode === 'orbit' ? `  ｜ 距離 ${viewer.orbit.dist.toFixed(0)} m` : '  ｜ 目線 1.6 m');
    // ラベル
    const show = viewer.layerVisible.labels, showB = viewer.layerVisible.bldgLabels;
    const W = canvas.clientWidth, H = canvas.clientHeight;
    updatePinLabels(W, H);
    const cands = [];
    viewer.map.pois.forEach((p, i) => {
      const el = labelEls[i];
      if (!(p.kind === 'building' ? showB : show)) { el.style.display = 'none'; return; }
      const dx = p.pos[0] - cam.eye[0], dy = p.pos[1] + cam.eye[2], dz = p.pos[2] - cam.eye[1];
      const dist = Math.hypot(dx, dy, dz);
      const walk = viewer.mode === 'walk';
      const maxD = p.kind === 'building' ? (walk ? 140 : 650) : (walk ? 260 : 380);
      const q = viewer.project(p.pos);
      if (q[3] <= 0 || dist > maxD || Math.abs(q[0]) > 1.1 || Math.abs(q[1]) > 1.1) { el.style.display = 'none'; return; }
      cands.push({ el, dist, x: (q[0] * 0.5 + 0.5) * W, y: (0.5 - q[1] * 0.5) * H, kind: p.kind });
    });
    cands.sort((a, b) => (a.kind === 'building') - (b.kind === 'building') || a.dist - b.dist);
    const placed = [];
    for (const c of cands) {
      const overlap = placed.some(o => Math.abs(o.x - c.x) < 90 && Math.abs(o.y - c.y) < 22);
      if (overlap || placed.length > (viewer.mode === 'walk' ? 14 : 45)) { c.el.style.display = 'none'; continue; }
      placed.push(c);
      c.el.style.display = '';
      c.el.style.left = c.x + 'px';
      c.el.style.top = c.y + 'px';
      c.el.style.opacity = Math.max(0.35, 1 - c.dist / 900);
    }
  };

  function showInfo(fid) {
    viewer.selected = fid;
    const f = viewer.featById.get(fid);
    if (!f) { $('info').style.display = 'none'; return; }
    const rows = [
      ['種別', f.kind === 'building_part' ? '建物（部分）' : '建物'],
      f.height != null ? ['高さ', `${f.height} m` + (f.min_height ? `（${f.min_height} m から）` : '')] : null,
      ['データ', f.source === 'PLATEAU' ? '国土交通省 PLATEAU（LOD2・テクスチャ付き）' : 'OpenStreetMap'],
      f.levels != null ? ['階数', `${f.levels} 階`] : null,
      ...Object.entries(f.tags || {}).map(([k, v]) => [k, v]),
      f.osm ? ['OSM', `<a href="https://www.openstreetmap.org/${esc(f.osm)}" target="_blank" rel="noopener">${esc(f.osm)}</a>`] : null,
    ].filter(Boolean);
    $('infoBody').innerHTML = `<h2>${esc(f.name || '名称不明の建物')}</h2><table>` +
      rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${k === 'OSM' ? v : esc(v)}</td></tr>`).join('') + '</table>';
    $('info').style.display = 'block';
  }
  $('infoClose').onclick = () => { viewer.selected = 0; $('info').style.display = 'none'; };

  // ---- ファイル
  $('btnOpen').onclick = () => $('file').click();
  $('file').onchange = async e => {
    const f = e.target.files[0];
    if (f) openBuffer(await f.arrayBuffer(), f.name);
    e.target.value = '';
  };
  let dragDepth = 0;
  window.addEventListener('dragenter', e => { e.preventDefault(); dragDepth++; $('drop').classList.add('show'); });
  window.addEventListener('dragleave', e => { e.preventDefault(); if (--dragDepth <= 0) { dragDepth = 0; $('drop').classList.remove('show'); } });
  window.addEventListener('dragover', e => e.preventDefault());
  window.addEventListener('drop', async e => {
    e.preventDefault(); dragDepth = 0; $('drop').classList.remove('show');
    const f = e.dataTransfer.files[0];
    if (f) openBuffer(await f.arrayBuffer(), f.name);
  });

  // ---- 視点・設定
  const modeBtns = () => {
    $('modeOrbit').classList.toggle('on', viewer.mode === 'orbit');
    $('modeWalk').classList.toggle('on', viewer.mode === 'walk');
  };
  $('modeOrbit').onclick = () => { viewer.setMode('orbit'); modeBtns(); };
  $('modeWalk').onclick = () => { viewer.setMode('walk'); modeBtns(); };
  $('btnHome').onclick = () => { viewer.home(); modeBtns(); };
  $('poiSelect').onchange = e => {
    if (e.target.value === '') return;
    const p = viewer.map.pois[+e.target.value];
    viewer.flyTo(p.pos, p.kind === 'building' ? Math.max(160, p.pos[2] * 2.2) : 110);
    modeBtns();
    e.target.value = '';
  };
  const timeLbl = () => {
    const h = Math.floor(viewer.hour), m = Math.round((viewer.hour - h) * 60);
    $('timeLbl').textContent = viewer.night ? '夜（月明かり）' : `${h}:${String(m).padStart(2, '0')}`;
  };
  function setNight(on) {
    viewer.night = on;
    $('night').checked = on;
    $('time').disabled = on;
    timeLbl();
  }
  $('night').onchange = e => setNight(e.target.checked);
  $('time').oninput = e => { viewer.hour = +e.target.value; viewer.shadowDirty = true; timeLbl(); };
  timeLbl();
  $('shadows').onchange = e => { viewer.shadowsOn = e.target.checked; };
  $('windows').onchange = e => { viewer.windowsOn = e.target.checked; };

  // ---- マウス
  let drag = null;
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', e => {
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, pan: e.button === 2 || e.shiftKey || e.button === 1 };
    canvas.classList.add('dragging');
  });
  canvas.addEventListener('pointermove', e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) viewer.pan(dx, dy); else viewer.rotate(dx, dy);
  });
  canvas.addEventListener('pointerup', e => {
    if (drag && Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) < 4 && e.button === 0 && viewer.map) {
      if (placing) {
        const hit = viewer.raycast(e.clientX, e.clientY);
        if (hit) openPinDialog(null, hit.point);
      } else {
        showInfo(viewer.pick(e.clientX, e.clientY));
      }
    }
    drag = null;
    canvas.classList.remove('dragging');
  });
  canvas.addEventListener('wheel', e => { e.preventDefault(); viewer.zoom(e.deltaY); }, { passive: false });

  // ---- キーボード
  window.addEventListener('keydown', e => {
    if (e.code === 'Escape') { cancelPin(); return; }
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
    if (e.code === 'KeyB') { toggleBldgLabels(); return; }
    if (e.code === 'KeyN') { setNight(!viewer.night); return; }
    if (e.code === 'KeyV') { viewer.setMode(viewer.mode === 'orbit' ? 'walk' : 'orbit'); modeBtns(); return; }
    viewer.keys.add(e.code);
    if (e.code.startsWith('Arrow') && viewer.mode === 'walk') e.preventDefault();
  });
  window.addEventListener('keyup', e => viewer.keys.delete(e.code));
  window.addEventListener('blur', () => viewer.keys.clear());

  // ---- ピン
  let current = null;      // { buf, name }
  let placing = false;
  let editing = null;      // 編集中のピン（新規なら null）
  let draftPos = null;
  let draftColor = 'red';
  const pinKey = () => current && `tm3d:pins:${viewer.map.meta.name || ''}:${current.name}:${current.buf.byteLength}`;

  function loadPins(map) {
    let pins = map.pins || [];
    try {
      const saved = localStorage.getItem(pinKey());
      if (saved) pins = JSON.parse(saved);
    } catch (e) { /* localStorage 不可 */ }
    viewer.pins = pins;
    renderPinList();
  }
  function persistPins() {
    try { localStorage.setItem(pinKey(), JSON.stringify(viewer.pins)); } catch (e) { /* 容量超過など */ }
    renderPinList();
  }
  function renderPinList() {
    const box = $('pinList');
    box.innerHTML = viewer.pins.length ? '' : '<div style="color:var(--muted);font-size:12px">まだピンはありません</div>';
    for (const pin of viewer.pins) {
      const row = document.createElement('div');
      row.className = 'pinrow';
      const c = PIN_COLORS[pin.color] || PIN_COLORS.red;
      row.innerHTML = `<span class="dot" style="background:rgb(${c.join(',')})"></span><span class="nm" title="移動">${esc(pin.name)}</span>` +
        '<button title="編集">✎</button>';
      row.querySelector('.nm').onclick = () => { viewer.flyTo(pin.pos, 90); modeBtns(); };
      row.querySelector('button').onclick = () => openPinDialog(pin);
      box.appendChild(row);
    }
  }
  function setPlacing(on) {
    placing = on;
    $('btnPin').classList.toggle('on', on);
    $('pinHint').classList.toggle('show', on);
    canvas.classList.toggle('placing', on);
  }
  function cancelPin() {
    setPlacing(false);
    $('pinDialog').classList.remove('show');
  }
  const colorBox = $('pinColors');
  for (const [name, c] of Object.entries(PIN_COLORS)) {
    const sp = document.createElement('span');
    sp.style.background = `rgb(${c.join(',')})`;
    sp.dataset.color = name;
    sp.onclick = () => { draftColor = name; syncColors(); };
    colorBox.appendChild(sp);
  }
  const syncColors = () => colorBox.querySelectorAll('span').forEach(sp => sp.classList.toggle('sel', sp.dataset.color === draftColor));

  function openPinDialog(pin, pos) {
    setPlacing(false);
    editing = pin;
    draftPos = pin ? pin.pos : pos.map(v => Math.round(v * 100) / 100);
    draftColor = pin ? pin.color : draftColor;
    $('pinDlgTitle').textContent = pin ? 'ピンを編集' : 'ピンを追加';
    $('pinName').value = pin ? pin.name : '';
    $('pinNote').value = pin ? (pin.note || '') : '';
    $('pinDelete').style.display = pin ? '' : 'none';
    const [lat, lon] = viewer.enuToLatLon(draftPos[0], draftPos[1]);
    $('pinCoord').textContent = `緯度 ${lat.toFixed(6)} / 経度 ${lon.toFixed(6)} / 高さ ${(draftPos[2] + (viewer.map.origin.alt || 0)).toFixed(1)} m`;
    syncColors();
    $('pinDialog').classList.add('show');
    setTimeout(() => $('pinName').focus(), 0);
  }
  $('pinOk').onclick = () => {
    const name = $('pinName').value.trim();
    if (!name) { $('pinName').focus(); $('pinName').placeholder = '名前を入力してください'; return; }
    const note = $('pinNote').value.trim();
    if (editing) Object.assign(editing, { name, note, color: draftColor, updated: new Date().toISOString() });
    else viewer.pins.push({ id: 'pin-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
      name, note, color: draftColor, pos: draftPos, created: new Date().toISOString() });
    $('pinDialog').classList.remove('show');
    persistPins();
  };
  $('pinName').addEventListener('keydown', e => { if (e.key === 'Enter') $('pinOk').click(); });
  $('pinCancel').onclick = cancelPin;
  $('pinDelete').onclick = () => {
    if (editing && confirm(`ピン「${editing.name}」を削除しますか？`)) {
      viewer.pins = viewer.pins.filter(p => p !== editing);
      $('pinDialog').classList.remove('show');
      persistPins();
    }
  };
  $('btnPin').onclick = () => setPlacing(!placing);
  $('pinsVisible').onchange = e => { viewer.pinsVisible = e.target.checked; };
  $('btnSavePins').onclick = async () => {
    if (!current) return;
    const blob = TM3D.withPins(current.buf, viewer.pins);
    const fname = current.name.endsWith('.tm3d') ? current.name : current.name + '.tm3d';
    try {
      if (window.showSaveFilePicker) {
        const h = await showSaveFilePicker({ suggestedName: fname,
          types: [{ description: 'TM3D 3D地図', accept: { 'application/octet-stream': ['.tm3d'] } }] });
        const w = await h.createWritable();
        await w.write(blob); await w.close();
      } else {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob); a.download = fname; a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      }
    } catch (e) {
      if (e.name !== 'AbortError') alert('保存に失敗しました: ' + e.message);
    }
  };

  // ---- インストール版アプリ: 開いている間はアプリ本体へ生存通知を送る（閉じると本体が終了）
  if (new URLSearchParams(location.search).get('app') === '1') {
    const ping = () => fetch('/__alive', { cache: 'no-store' }).catch(() => {});
    ping();
    setInterval(ping, 5000);
  }

  // ---- URL 指定 (?file=...) で自動読み込み（http で配信している場合）
  const q = new URLSearchParams(location.search).get('file');
  if (q) {
    fetch(q).then(r => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); })
      .then(buf => openBuffer(buf, decodeURIComponent(q.split('/').pop())))
      .catch(e => console.warn('自動読み込みに失敗:', e));
  }
})();
