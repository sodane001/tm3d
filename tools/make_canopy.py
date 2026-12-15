"""札幌の窓や雨だまりの反射用。枝葉までの距離を 3 種まとめて表にする。

python tools/make_canopy.py
本体と同じ foliage.template と leaf_arrays から生成する。SciPy は生成時だけ必要。
"""
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))
import foliage


SIZE = 96
# 葉の先端を含めた一辺。鏡面では木の半径を基準に座標を引く。
EXTENT = 8. / 3.


def samples(pine):
    quads = foliage.template(pine)[0].reshape(-1, 4, 15)
    atlas = foliage.leaf_arrays()
    material = quads[:, 0, 10].astype("i4")
    volume = np.zeros((SIZE, SIZE, SIZE), dtype="u1")
    for leaf, nu, nv in ((True, 16, 16), (False, 2, 38)):
        # 葉の透明部分を捨てる。枝は細いので長さ方向に密に刻む。
        use = material >= 0 if leaf else material < 0
        p = quads[use, :, :3]
        v, u = np.mgrid[:nv, :nu].reshape(2, -1).astype("f4")
        u, v = (u+.5)/nu, (v+.5)/nv
        weights = np.stack(((1-u)*(1-v), u*(1-v), u*v, (1-u)*v), axis=-1)
        pts = (weights @ p).reshape(-1, 3)
        if leaf:
            layers = material[use, None]
            mask = atlas[layers, (v*len(atlas[0])).astype(int), (u*len(atlas[0])).astype(int)]
            mask = mask.reshape(-1, 4)
            present = mask[:, 3] > 96
            pts = pts[present]
            values = 2 + (mask[present, 0] // 21)
        else:
            values = 1
        xyz = np.floor(pts*(SIZE/EXTENT)+SIZE*.5).astype("i4")
        ok = np.all((xyz >= 0) & (xyz < SIZE), axis=1)
        x, y, z = xyz[ok].T
        volume[z,y,x] = values[ok] if leaf else values
    return volume


def encode(voxels):
    # 1 は木の肌、2..15 は葉色。16 以上は空気で、次の枝葉まで進める距離。
    dist = distance_transform_edt(voxels == 0)
    space = np.floor(dist * 5 + 16).clip(16, 255)
    return np.where(voxels, voxels, space).astype(np.uint8)


def main():
    crown = samples(False)
    needles = samples(True)
    branches = np.where(crown == 1, 1, 0)
    destination = ROOT / "native" / "data" / "canopy.npz"
    np.savez_compressed(destination, table=np.stack([encode(a) for a in (crown, branches, needles)]))
    print(destination, destination.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
