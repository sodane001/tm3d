"""札幌の近景用シャドウマップ。建物・幹の静的な深度を残して揺れる葉だけを更新する。"""
from __future__ import annotations

import math

import moderngl
import numpy as np
import seasons


def snapped(vp, size):
    """注視点を動かしたときに影が泳がないよう、世界原点を深度画像の格子にそろえる。"""
    vp = np.array(vp, float)
    k = size * .5
    vp[:2, 3] = np.round(vp[:2, 3] * k) / k
    return vp


def visible_cells(cells, vp):
    """光源の正射影の箱と交わる描画区画。遠くのビルが落とす影も含める。"""
    if cells is None:
        return None
    c, r = cells["center"], cells["extent"]
    # 太陽の視線に垂直な二方向。奥行きは GPU で切り取る。
    projected = np.einsum("ij,kj->ik", c, vp[:2, :3]) + vp[:2, 3]
    radius = np.einsum("ij,kj->ik", r, np.abs(vp[:2, :3]))
    return (np.abs(projected) <= 1.0001 + radius).all(axis=1)


class Detail:
    def __init__(self, ctx, level):
        self.level = level
        limit = ctx.info.get("GL_MAX_TEXTURE_SIZE",4096)
        size = min(limit, (768,1536,3072,3584,4096)[level])
        self.resources = []
        # copy_framebuffer は深度だけの FBO ではコピーしないので、R8 を 1 枚ずつ添える。
        while True:
            try:
                self.static, self.shadow = [self._target(ctx, size) for _ in range(2)]
                break
            except (moderngl.Error, MemoryError):
                self.release()
                if size <= 768:
                    raise
                size //= 2
        self.size = size
        self.tex = self.shadow.depth_attachment
        self.raw = ctx.sampler(texture=self.tex, filter=(moderngl.NEAREST,moderngl.NEAREST),
                               compare_func="?",repeat_x=False,repeat_y=False)
        self.resources.append(self.raw)
        self.center, self.radius, self.fade = np.zeros(3), 0., 0.
        self.vp = np.eye(4)
        self.span = 1.
        self.last = None
        self.winter = None

    def _target(self, ctx, size):
        depth = ctx.depth_texture((size,size))
        self.resources.append(depth)
        depth.compare_func = "<="
        depth.repeat_x = depth.repeat_y = False
        depth.filter = moderngl.LINEAR, moderngl.LINEAR
        aux = ctx.renderbuffer((size,size),1)
        self.resources.append(aux)
        fbo = ctx.framebuffer([aux],depth_attachment=depth)
        self.resources.append(fbo)
        return fbo

    def release(self):
        for obj in self.resources[::-1]:
            obj.release()
        self.resources.clear()

    @staticmethod
    def focus(r, cam):
        eye = cam["eye"]
        if r.mode == "walk":
            yaw = r.walk["yaw"]
            return eye - 20. * np.array([math.sin(yaw),0.,math.cos(yaw)]), 48., 1.
        target = np.asarray(r.orbit["target"])
        d = float(r.orbit["dist"])
        return target*.82 + eye*.18, min(max(44.,d*.86),125.), min(1.,max(0.,(300.-d)/92.))

    def changed(self, c, radius):
        return (self.last is None or np.linalg.norm(self.center-c) > radius*.18
                or abs(self.radius - radius) > radius*.18)

    def animate(self, r, eye, tick, force=False):
        foliage = r.foliage if r.layer_visible.get(5, True) else None
        winter = seasons.calendar(r)[2]
        if not force and self.last is not None and winter == self.winter:
            if not foliage or not r.sway or abs(tick-self.last) < 1./(8.,12.,18.,24.,36.)[self.level]:
                return
        ctx = r.ctx
        self.last = tick
        self.winter = winter
        ctx.copy_framebuffer(self.shadow,self.static)
        if foliage is not None:
            self.shadow.use()
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
            foliage.cast(r, self.vp, eye, tick, winter, force)


def bind(near, p, on):
    if near is not None and on and near.fade > .0:
        near.tex.use(location=8)
        if "uBlockers" in p:
            near.raw.use(location=14)
            p["uBlockers"].value = 14
        p["uNearMap"].value = 8
        p["uNearVP"].write(np.ascontiguousarray(near.vp.T,"f4").tobytes())
        p["uNearInfo"].value = (near.radius * 2. / near.size,near.span,near.fade,float(near.level))
    else:
        # sampler2DShadow は同じ型の遠景用テクスチャだけを共有する。
        p["uNearMap"].value = 1
        if "uBlockers" in p:
            p["uBlockers"].value = 2
        p["uNearInfo"].value = (1.,1.,0.,0.)


NEAR = """
uniform sampler2DShadow uNearMap;
uniform sampler2D uBlockers;
uniform mat4 uNearVP;
// 1 画素の実寸、深度の幅、遠景との混合、品質
uniform vec4 uNearInfo;

vec2 diskTurn(vec2 d) { return mat2(-.737369,.675490,-.675490,-.737369)*d; }

// 遮る物との距離から太陽の半影の幅を求める。葉の上では短いフィルタだけを使う。
float visibility(vec3 pos, vec3 n, float farLight, bool fine) {
    if (uNearInfo.z <= 0.) return farLight;
    float stepM = uNearInfo.x;
    float depthM = uNearInfo.y;
    vec3 q = (uNearVP*vec4(pos+n*stepM*.53,1.)).xyz * .5 + .5;
    vec2 boundary = min(q.xy,1.-q.xy);
    float use = smoothstep(.005,.115,min(boundary.x,boundary.y))*uNearInfo.z;
    if (use <= .0 || q.z < 0. || q.z > 1.) return farLight;
    vec2 texel = 1./vec2(textureSize(uNearMap,0));
    float z = q.z - (stepM*.43+.002)/depthM;
    vec2 slope = mat3(uNearVP)[0].xy*n.x + mat3(uNearVP)[1].xy*n.y + mat3(uNearVP)[2].xy*n.z;
    slope *= .5*stepM/texel / max(.14,abs(dot(n,uSunDir)));
    // サンプル位置での受け側の平面の高さも補正。斜光のときの縞模様を防ぐ。
    float radius = .93;
    if (fine && uNearInfo.w > .5) {
        float blocker = .0, mass = .0;
        vec2 dir = vec2(.537,.147);
        for (int i=0; i<6; ++i) {
            vec2 tap = dir*min(12.,.32/stepM);
            float raw = textureLod(uBlockers,q.xy+tap*texel,.0).r;
            float gap = (z-raw)*depthM + min(.0,dot(tap,slope));
            if (gap > .09) {
                blocker += gap;
                mass += 1.;
            }
            dir = diskTurn(dir)*1.11;
        }
        radius = clamp(.83 + blocker/max(1.,mass)*.00465/stepM, .83, 10.);
    }
    vec2 spin = vec2(.962,.273);
    float total = texture(uNearMap,vec3(q.xy,z));
    int count = fine ? (uNearInfo.w > 2.5 ? 16 : uNearInfo.w > 1.5 ? 10 : 5) : 4;
    for (int i=0; i<count; i++) {
        vec2 tap = spin * radius * sqrt((float(i)+.66)/float(count));
        total += texture(uNearMap,vec3(q.xy+tap*texel,z+min(.0,dot(tap,slope))/depthM));
        spin = diskTurn(spin);
    }
    return mix(farLight,total/(1.+float(count)),use);
}
"""
