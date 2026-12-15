"""札幌の地図だけを撮影する。表示用のフレームとは別に、指定解像度で投影し直す。

各画素をわずかにずらして空や映り込みも含めて線形光で積分する。
ウィンドウの大きさ、ディスプレイの DPI、UI のレイアウトには依存しない。
"""
from contextlib import ExitStack
import math

import moderngl

import shaders


def exposure_samples(seconds):
    """水・雨・流星用のシャッター。長い露光では動きを細かく分ける。"""
    if not .0 <= seconds <= .5:
        raise ValueError("露光時間は 0 から 0.5 秒までです")
    return 4 if not seconds else 16 if seconds<=.125 else 64


def offsets(count):
    """中心対称で横と縦の標本を重複させない。4 点は回転した格子。"""
    if count not in (1,2,4,8,16,64):
        raise ValueError("標本数は 1、2、4、8、16、64 のいずれかです")
    if count == 1:
        return ((0.,0.),)
    if count == 2:
        return ((-.25,-.25),(.25,.25))
    if count == 4:
        return ((-.375,-.125),(.125,-.375),(-.125,.375),(.375,.125))
    step = {8:3,16:7,64:25}[count]
    center = count//2
    # シャッターの時間軸を画面の左右方向と揃えると、片側に動く物だけがぶれる。
    # 時間と位置の相関が小さい順に並べ、前半・後半の標本を中心の反対側に置く。
    first = (3,7,1,2) if count==8 else (7,15,6,5,1,11,3,2)
    if count==64:
        # 連続する二つの時刻で同じ方向に寄らないように反転する。
        first = tuple(i if j%2 else 63-i for j in range(32) for i in ((j*13+5)%32,))
    order = first+tuple(count-1-i for i in reversed(first))
    return tuple(((i+.5)/count-.5,((i*step+step//2+center)%count+.5)/count-.5)
                 for i in order)


ACCUMULATE = """#version 330 core
uniform sampler2D uFrame;
uniform float uWeight;
out vec4 o;
void main() {
    vec3 x=texelFetch(uFrame,ivec2(gl_FragCoord.xy),0).rgb;
    vec3 rgb=mix(x/12.92,pow((x+.055)/1.055,vec3(2.4)),step(.04045,x));
    o=vec4(rgb*uWeight,.0);
}
"""

OUTPUT = """#version 330 core
uniform sampler2D uSum;
out vec4 o;
void main() {
    ivec2 size=textureSize(uSum,0);
    ivec2 p=ivec2(gl_FragCoord.xy);
    vec3 x=max(vec3(.0),texelFetch(uSum,ivec2(p.x,size.y-1-p.y),0).rgb);
    vec3 rgb=mix(12.92*x,1.055*pow(x,vec3(1./2.4))-.055,step(.0031308,x));
    float noise=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    o=vec4(rgb+(noise-.5)/255.,1.);
}
"""


class Capture:
    """同じ寸法で繰り返し撮影できる。利用側は GL が有効な間に with で囲む。"""
    def __init__(self, r, size):
        self.r = r
        self.ctx = r.ctx
        self.size = tuple(int(x) for x in size)
        if min(self.size)<1 or max(self.size)>4096 or math.prod(self.size)>3840*2160:
            raise ValueError("撮影サイズは最大 4K です")
        if not r.sapporo or r.shader<3:
            raise ValueError("札幌の「リアル」か「写実」で撮影できます")

    def __enter__(self):
        ctx = self.ctx
        r = self.r
        self.resources = ExitStack()
        def keep(obj):
            self.resources.callback(obj.release)
            return obj
        self.previous = (r.cam,r.size,getattr(r,"fov",None),r.pins_visible,r.bloom_on,r.q,r.tick)
        self.destination = ctx.fbo or ctx.detect_framebuffer()
        self.viewport = ctx.viewport
        r.pins_visible = False
        # 出力画素数は固定。低・中画質でも表示倍率を掛けずに本来の解像度を使う。
        r.q = dict(r.q,scale=1.,msaa=min(r.q["msaa"],4))
        r.bloom_on = True
        try:
            self.image = keep(ctx.texture(self.size,4,dtype="f1"))
            self.total = keep(ctx.texture(self.size,4,dtype="f2"))
            self.frame = keep(ctx.framebuffer([self.image]))
            self.stack = keep(ctx.framebuffer([self.total]))
            self.accum = keep(ctx.program(vertex_shader=shaders.postVS,fragment_shader=ACCUMULATE))
            self.resolve = keep(ctx.program(vertex_shader=shaders.postVS,fragment_shader=OUTPUT))
            self.adder = keep(ctx.vertex_array(self.accum,[]))
            self.reader = keep(ctx.vertex_array(self.resolve,[]))
            self.accum["uFrame"].value = 0
            self.resolve["uSum"].value = 0
            return self
        except Exception:
            self.close()
            raise

    def expose(self, tick, seconds, *, fine=False):
        """中心時刻を保ち、動く水や流星だけに残像をつける。視点・太陽・天球の時刻は固定。"""
        if fine and seconds==.0:
            return self.take(tick,16)
        return self.take(tick,exposure_samples(seconds),shutter=lambda f:tick+seconds*f)

    def take(self, tick, samples=4, *, shutter=None):
        """RGB、左上から。通常は全標本の時刻を固定。動画では露光中の視点を指定できる。"""
        ctx = self.ctx
        pattern = offsets(samples)
        self.stack.use()
        self.stack.clear()
        for index,offset in enumerate(pattern):
            time_s = tick if shutter is None else shutter((index+.5)/samples-.5)
            self.r.frame(self.frame,*self.size,0.,time_s=time_s,pixel_offset=offset)
            if not self.r.targets:
                raise RuntimeError("描画用のメモリが不足しています。画質か撮影サイズを下げてください。")
            ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.ONE,moderngl.ONE)
            self.stack.use()
            ctx.viewport = (0,0,*self.size)
            self.image.use(0)
            self.accum["uWeight"].value = 1./samples
            self.adder.render(moderngl.TRIANGLES,vertices=3)
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
        self.frame.use()
        self.total.use(0)
        self.reader.render(moderngl.TRIANGLES,vertices=3)
        result = self.frame.read(components=3,alignment=1)
        err = ctx.error
        if err!="GL_NO_ERROR":
            raise RuntimeError(f"撮影時に OpenGL のエラーが発生しました（{err}）")
        return result

    def close(self):
        r = self.r
        r.cam,r.size,r.fov,r.pins_visible,r.bloom_on,r.q,r.tick = self.previous
        self.ctx.disable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.DEFAULT_BLENDING
        # 一時バッファを破棄する前に元の描画先を再度有効にする。次のフレームで
        # ModernGL が解放済みの名前を使って FBO を作り直すことを防ぐ。
        self.destination.use()
        self.ctx.viewport = self.viewport
        self.resources.close()
        if r.targets and (r.targets["size"]!=r.render_size(*r.size) or
                          r.targets["msaa"]!=min(r.q["msaa"],self.ctx.max_samples)):
            r._release_targets()

    def __exit__(self, *exc):
        self.close()
