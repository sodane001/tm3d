"""札幌の遠景用に建物の中心、外接矩形と高さ、街区ごとの建物密度を集計する。

出典は国土交通省 PLATEAU 札幌市 2020 年度と Flateau。
(c) Pacific Spatial Solutions, inc. 2023, CC BY 4.0
https://source.coop/pacificspatial/flateau
https://www.mlit.go.jp/plateau/
再生成には pyarrow、shapely 2、scipy が必要。ビューアには不要。
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URL = "https://data.source.coop/pacificspatial/flateau/parquet/01100_sapporo-shi_2020_building_lod0.parquet"
SHA256 = "44a23896694141652b02b5faf3ed8917c27af0cfc8e262d396e6d5603d61f095"
DEST = ROOT/"native"/"data"/"sapporo_skyline.npz"


def blocks(file, lat, lon):
    import pyarrow.parquet as pq
    import shapely as sh
    if sha256(file.read_bytes()).hexdigest()!=SHA256:
        raise ValueError("入力の版を確認してください。変換対象 "+URL)
    rows = pq.ParquetFile(file)
    scale = np.array([np.cos(np.deg2rad(lat)),-1.])*np.deg2rad(1.)*6378137.
    data = []
    for table in rows.iter_batches(batch_size=32768,columns=["GEOM","cal_area_m2","cal_zmin_m","cal_height_m"]):
        a,z,h = (table.column(i).to_numpy(zero_copy_only=False) for i in (1,2,3))
        take = ((a>30.) | (h>9.)) & (h>3.6)
        # 地形と同じ局所平面。大きな建物で光の来る側と陰側を描き分けられるように方位を残す。
        geom = sh.from_wkb(table.column(0).to_numpy(zero_copy_only=False)[take])
        local = sh.transform(geom,lambda p:(p-[lon,lat])*scale)
        box = sh.oriented_envelope(local)
        valid = (sh.get_type_id(box)==3) & (sh.area(box)>1.)
        pts = sh.get_coordinates(box[valid]).reshape(-1,5,2)
        center = .5*(pts[:,0]+pts[:,2])
        edge = np.diff(pts[:,:3],axis=1)
        size = np.linalg.norm(edge,axis=2)
        fill = np.clip(np.sqrt(a[take][valid]/np.prod(size,axis=1)),.60,1.)
        yaw = np.arctan2(edge[:,0,1],edge[:,0,0]) % np.pi
        data.append(np.column_stack((center,z[take][valid],h[take][valid],size*fill[:,None],yaw)))
    return np.vstack(data)


def density(data):
    from scipy.ndimage import gaussian_filter
    # 40 m 区画ごとの延べ床規模の目安。建物がないところへ光の点を足さない。
    x,z,_,height,w,d,_ = data.T
    power = w*d*np.minimum(height,32.)
    pixels,_,_ = np.histogram2d(z,x,bins=1024,range=[[-20480,20480]]*2,weights=power)
    blocks = gaussian_filter(pixels,1.5)
    return np.rint(255*(1.-np.exp(-(.3*pixels+.7*blocks)/4750.))).astype("u1")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("parquet",type=Path)
    file = args.parse_args().parquet
    with np.load(DEST.with_name("sapporo_hills.npz")) as hills:
        origin = hills["origin"]
    data = blocks(file,*origin[:2])
    # 平面座標は m、標高は 25 cm、高さと辺長は 10 cm 単位。
    scale = np.array([1.,1.,4.,10.,10.,10.,2048./np.pi])
    order = np.lexsort((data[:,0],np.floor(data[:,1]/120.)))
    encoded = np.rint(data[order]*scale)
    if len(data)<400000 or not np.isfinite(encoded).all() or np.abs(encoded).max()>32767:
        raise ValueError("建物の数または座標に異常があります")
    np.savez_compressed(DEST,origin=origin,scale=scale,blocks=encoded.astype("<i2"),density=density(data))
    print(DEST, len(data), DEST.stat().st_size, sha256(DEST.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
