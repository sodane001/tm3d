"""NASA SVS の銀河座標の測光値から、描画用の輝度・色指数を格納する。

参照 https://svs.gsfc.nasa.gov/4851/ （銀経が左に増加する 2021 年修正版）
NASA/Goddard Space Flight Center Scientific Visualization Studio.
Gaia DR2: ESA/Gaia/DPAC. 制作 Ernie Wright (STC).
OpenEXR はこの変換コマンドだけで使用する。ネットワークからの自動取得はしない。
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

URL = "https://svs.gsfc.nasa.gov/vis/a000000/a004800/a004851/milkyway_2020_4k_gal.exr"
SHA256 = "fad63b36aa632c691d521cd9d8b828de9d29b4c2784276eec44e54c6cb159a49"
DEST = Path(__file__).resolve().parents[1]/"native"/"data"/"milky_way.npz"


def pack(path, out=DEST):
    import OpenEXR
    if sha256(path.read_bytes()).hexdigest()!=SHA256:
        raise ValueError("異なるファイルです。使用するデータは "+URL)
    with OpenEXR.File(str(path)) as f:
        data = f.channels()["RGB"].pixels.astype("f4")
    if data.shape!=(2048,4096,3) or not np.isfinite(data).all():
        raise ValueError("星のデータを確認してください")
    # 暗い領域の精度を保つため、輝度は平方根で符号化。色は長波長側と短波長側の比。
    r,g,b = data.transpose(2,0,1)
    intensity = np.sqrt(np.maximum(.0,g*.59+r*.26+b*.15))
    index = .5 + .5*(r-b)/np.maximum(r+b,.00025)
    rg = np.stack((intensity,index),axis=-1)
    rg = np.clip(np.rint(rg*255.),.0,255.).astype("u1")
    np.savez_compressed(out,rg=rg)
    print(out,rg.shape,sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exr",type=Path)
    pack(parser.parse_args().exr)
