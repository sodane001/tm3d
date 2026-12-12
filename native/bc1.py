"""写真テクスチャの S3TC（DXT1 / BC1）圧縮を numpy だけで行う。

ドライバに圧縮を任せると画面の描画スレッドが数十秒止まるため、読み込みスレッド側で
先に圧縮しておき、GPU へは圧縮済みのデータをそのまま渡す（VRAM は無圧縮の 1/8）。
方式は各 4×4 画素ブロックの色の範囲（最小～最大）を両端にする単純なもの。
"""
import ctypes
import sys

import numpy as np
from PIL import Image

GL_COMPRESSED_RGB_S3TC_DXT1 = 0x83F0
_LUT = np.array([1, 3, 2, 0], np.uint32)          # 端 c1 からの距離（0～3）→ DXT1 の番号
_SHIFT = (2 * np.arange(16, dtype=np.uint32))[None, :]
ROWS = 256                                        # 1 回に処理する画素の行数（4 の倍数）


def _encode_rows(a):
    """a: (h, w, 3) uint8（h, w は 4 の倍数）→ DXT1 のバイト列"""
    h, w = a.shape[:2]
    B = a.reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
    mx = B.max(1).astype(np.int32)
    mn = B.min(1).astype(np.int32)
    ins = (mx - mn) >> 4                          # 両端を少し内側へ寄せると誤差が減る
    mx -= ins
    mn += ins
    r0, g0, b0 = (mx[:, 0] * 31 + 127) // 255, (mx[:, 1] * 63 + 127) // 255, (mx[:, 2] * 31 + 127) // 255
    r1, g1, b1 = (mn[:, 0] * 31 + 127) // 255, (mn[:, 1] * 63 + 127) // 255, (mn[:, 2] * 31 + 127) // 255
    c0 = (r0 << 11) | (g0 << 5) | b0
    c1 = (r1 << 11) | (g1 << 5) | b1
    e0 = ((r0 << 3) | (r0 >> 2), (g0 << 2) | (g0 >> 4), (b0 << 3) | (b0 >> 2))
    e1 = ((r1 << 3) | (r1 >> 2), (g1 << 2) | (g1 >> 4), (b1 << 3) | (b1 >> 2))
    dot = np.zeros((len(B), 16), np.int32)
    dd = np.zeros(len(B), np.int32)
    for k in range(3):                            # 各画素を両端を結ぶ線へ射影する
        d = (e0[k] - e1[k]).astype(np.int32)
        dd += d * d
        t = B[:, :, k].astype(np.int32)
        t -= e1[k][:, None]
        t *= d[:, None]
        dot += t
    dot *= 6
    dd = dd[:, None]
    q = (dot >= dd).astype(np.uint32)
    q += dot >= 3 * dd
    q += dot >= 5 * dd
    bits = (_LUT[q] << _SHIFT).sum(1, dtype=np.uint32)
    bits[c0 == c1] = 0
    out = np.empty(len(B), dtype=[("c0", "<u2"), ("c1", "<u2"), ("ix", "<u4")])
    out["c0"], out["c1"], out["ix"] = c0, c1, bits
    return out.tobytes()


def _encode_level(a, pool):
    h, w = a.shape[:2]
    ph, pw = (-h) % 4, (-w) % 4
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="edge")
    parts = [a[y:y + ROWS] for y in range(0, a.shape[0], ROWS)]
    if pool is None or len(parts) == 1:
        return b"".join(_encode_rows(p) for p in parts)
    return b"".join(pool.map(_encode_rows, parts))


def encode_mipchain(size, data, pool=None):
    """RGB 画像 → [(幅, 高さ, DXT1 バイト列), …]（最大から 1×1 まで）"""
    w, h = size
    im = Image.frombuffer("RGB", (w, h), data, "raw", "RGB", 0, 1)
    levels = []
    while True:
        a = np.frombuffer(im.tobytes(), np.uint8).reshape(im.size[1], im.size[0], 3) if levels else \
            np.frombuffer(data, np.uint8).reshape(h, w, 3)
        levels.append((im.size[0], im.size[1], _encode_level(a, pool)))
        if im.size[0] == 1 and im.size[1] == 1:
            break
        im = im.resize((max(1, im.size[0] // 2), max(1, im.size[1] // 2)), Image.BOX)
    return levels


# ---------------------------------------------------------------- GPU へ渡す（圧縮済みのまま）
_fn = None


def _gl():
    global _fn
    if _fn is None:
        if sys.platform != "win32":
            raise RuntimeError("unsupported platform")
        dll = ctypes.WinDLL("opengl32")
        dll.wglGetProcAddress.restype = ctypes.c_void_p
        dll.wglGetProcAddress.argtypes = [ctypes.c_char_p]
        addr = dll.wglGetProcAddress(b"glCompressedTexImage2D")
        if not addr:
            raise RuntimeError("glCompressedTexImage2D")
        proto = ctypes.WINFUNCTYPE(None, ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_char_p)
        dll.glBindTexture.argtypes = [ctypes.c_uint, ctypes.c_uint]
        dll.glGetError.restype = ctypes.c_uint
        _fn = (dll, proto(addr))
    return _fn


def upload(glo, levels):
    """moderngl で作ったテクスチャ（番号 glo）へ、圧縮済みの全ミップを書き込む。現在の GL コンテキストで呼ぶこと。"""
    dll, comp = _gl()
    while dll.glGetError():
        pass
    dll.glBindTexture(0x0DE1, glo)
    for i, (w, h, blob) in enumerate(levels):
        comp(0x0DE1, i, GL_COMPRESSED_RGB_S3TC_DXT1, w, h, 0, len(blob), blob)
    if dll.glGetError():
        raise RuntimeError("compressed upload failed")
