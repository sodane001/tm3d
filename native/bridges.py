"""豊平川を横断する板状の高架に、画面用の欄干・梁・橋脚・照明を足す。

位置・幅・勾配は既存の道路と歩道の両端から採る。細部の寸法、色、柱の間隔は
景観表現用の推定。測量形状やファイルの道路、歩行用の床には書き戻さない。
"""
import math

import numpy as np


NAME = "河川橋の細部"
# 部材の色、粗さ・正面反射率・金属度・保水度。α が 250 の所だけ点灯する。
SURFACES = (
    ((133,129,122,255), (183,9,0,42)),     # コンクリート
    ((67,84,85,255), (106,15,158,27)),    # 塗装した鋼桁
    ((81,95,99,255), (85,18,191,22)),     # 高欄
    ((157,152,143,255), (146,10,16,91)),  # 笠石
    ((224,204,168,250), (62,14,25,0)),    # 灯具
    ((71,73,78,255), (180,10,0,124)),     # 橋面
    ((193,192,177,255), (160,12,0,61)),   # 区画線
    ((50,54,56,255), (92,13,192,34)),     # 継ぎ手
    ((108,162,195,250), (75,13,26,0)),    # 橋桁から下を照らす小灯
    ((245,178,93,250), (67,15,11,0)),     # 橋脚脇の照明
)


def _spans(pos, colors, mat, bounds):
    """幅のある車道と両脇の歩道を、互いの中心線の重なりでまとめる。"""
    if not len(pos) or len(pos) % 16 or colors is None or bounds is None or len(bounds)!=4 or not mat:
        return
    rect = pos.reshape(-1,16,3)[:,:4].astype(float)
    a = rect[:,:2].mean(1)
    b = rect[:,2:].mean(1)
    vec = b-a
    vec[:,1] = 0.
    lengths = np.linalg.norm(vec,axis=1)
    widths = np.linalg.norm((rect[:,0]-rect[:,1])[:,[0,2]],axis=1)
    axis = vec/np.maximum(.001,lengths[:,None])
    roads = (colors[::16,0] == 95) & (lengths>60.) & (lengths < 410.)
    (w,h),comp,raw,_ = mat
    if comp != 1 or raw is None:
        return
    field = np.frombuffer(raw,"u1").reshape(h,w)
    x0,y0,x1,y1 = bounds
    done = set()
    for i in np.argsort(widths)[::-1]:
        if not roads[i] or not 6.5 <= widths[i] <= 29. or i in done:
            continue
        start, tangent = a[i],axis[i]
        length = lengths[i]
        across = np.array([-tangent[2],.0,tangent[0]])
        test = start + vec[i]*np.linspace(.0,1.,64)[:,None]
        ix = np.clip(((test[:,0]-x0)*w/(x1-x0)).astype(int),0,w-1)
        iz = np.clip(((test[:,2]+y1)*h/(y1-y0)).astype(int),0,h-1)
        if np.count_nonzero(field[iz,ix]==15) * length/64 < 15.:
            continue
        mid = (a+b)*.5-start
        along = mid@tangent
        off = mid@across
        together = roads & (np.abs(axis@tangent)>.989) & (np.abs(off)<21.)
        together &= (np.abs(along-.5*length)<.30*length) & (lengths>.56*length)
        done.update(np.flatnonzero(together))
        sides = off[together]
        half = widths[together]*.50
        left, right = (sides-half).min(), (sides+half).max()
        if right-left > 36.:
            continue
        group = (colors[::16,0] == 95) & (np.abs(axis@tangent) > .963)
        group &= (off > left-1.) & (off < right+1.) & (along > -.5) & (along < length+.5)
        yield start.copy(),tangent,across,length,left,right,np.flatnonzero(group)


def _approach(start,axis,across,ground):
    """元の高架の一律の持ち上げ量を、隣の道から両端に入れる高さに直す。"""
    points = start - axis*np.arange(4.,9.,2.)[:,None] + across*np.array([-1.,.0,1.])[:,None]
    lane = np.median(ground(points[:,0],points[:,2]))
    return max(start[1]-8., min(lane+.055,start[1]))


def _box_mesh():
    corners = np.array([[x,y,z] for z in (-1,1) for y in (-1,1) for x in (-1,1)],"f4")
    order = [[0,4,6,2],[1,3,7,5],[0,1,5,4],[2,6,7,3],[0,2,3,1],[4,5,7,6]]
    unit = corners[order].reshape(24,3)
    n = np.repeat(np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]],"f4"),4,axis=0)
    return unit,n


def details(mesh, mat, bounds, ground):
    """箱ごとに局所座標で作り、行列で橋の軸と横断勾配に合わせる。"""
    unit, flat = _box_mesh()
    positions,normals,material,lamps,footings = [],[],[],[],[]
    for start,axis,across,length,left,right,members in _spans(mesh["pos"],mesh["col"],mat,bounds):
        end = start+axis*length
        end[1] = mesh["pos"].reshape(-1,16,3)[members,2:4,1].max()
        start[1] = _approach(start,axis,across,ground)
        end[1] = _approach(end,-axis,across,ground)
        slope = (end[1]-start[1])/length
        # 元の板の厚さを保ち、車道と歩道が同じ高さになるようにする。
        blocks = mesh["pos"].reshape(-1,16,3)
        deck = blocks[members]
        upper = np.array([0,1,2,3,1,0,3,2,0,3,3,0,2,1,1,2])
        level = start[1] + ((deck-start)@axis)*slope
        blocks[members,:,1] = level+deck[:,:,1]-deck[:,upper,1]
        parts = []
        def box(x,y,z,dx,dy,dz,finish):
            parts.append((x,y,z,dx*.5,dy*.5,dz*.5,finish))
        north = axis.copy()
        north[1] = slope
        transform = np.stack((north,[0.,1.,0.],across))
        center = (left+right)*.5
        w = right-left
        half = length*.5
        spans = max(2,round(length/47.))
        step = length/spans
        # 路面と張り出し部、両端の縁石・高欄・支柱
        box(half,-.20,center,length,.53,w+.30,5)
        lanes = max(2,round((w-4.6)/3.55))
        for lane in range(1,lanes):
            z = left+2.29+(w-4.58)*lane/lanes
            if 2*lane == lanes:
                box(half,.081,z,length,.020,.139,6)
            else:
                for i in range(1,int(length//9)):
                    box(i*9,.081,z,4.5,.020,.12,6)
        for sign,edge in ((-1,left),(1,right)):
            pavement = edge-1.13*sign
            box(half,.12,pavement,length,.19,2.26,3)
            box(half,.235,edge,length,.24,.28,0)
            box(half,1.236,edge,length,.103,.115,2)
            box(half,.921,edge,length,.045,.062,2)
            box(half,.546,edge,length,.063,.071,2)
            box(half,-.315,edge,length,.79,.38,3)
            box(half,-1.19,edge-.15*sign,length,1.13,.23,1)
            box(half,-1.78,edge-.15*sign,length,.137,.53,2)
            box(half,-.624,edge-.15*sign,length,.15,.54,2)
            box(half,.077,edge-2.51*sign,length,.009,.134,6)
            intervals = max(1,round(length/1.87))
            for i in range(intervals+1):
                x = length*i/intervals
                box(x,.772,edge,.076,.94,.094,2)
                if i%2 == 0:
                    box(x,-1.14,edge,.118,1.19,.135,1)
            # 橋灯。光源の実寸は小さくし、ハイライトのにじみで光量を表す。
            for x in np.linspace(7.,length-7.,max(2,round(length/29.))):
                z=edge-.26*sign
                box(x,.53,z,.33,.67,.33,0)
                box(x,3.37,z,.145,5.54,.145,2)
                box(x,6.02,z-.56*sign,.112,.123,1.24,2)
                box(x,6.03,z-1.11*sign,.46,.18,.87,2)
                box(x,5.905,z-1.11*sign,.41,.103,.78,4)
                lamps.append((*(start+np.array([x,5.853,z-1.11*sign])@transform),1.,.802,.545,1.25,0.))
            for x in np.linspace(3.3,length-3.3,max(2,round(length/9.))):
                z = edge-.064*sign
                box(x,-1.874,z,.73,.060,.134,8)
                lamps.append((*(start+np.array([x,-1.99,z])@transform),.46,.739,1.,.69,0.))
        for z in np.linspace(left+1.33,right-1.33,max(3,int(w/3.4))):
            box(half,-1.431,z,length,.973,.28,1)
            box(half,-1.95,z,length,.09,.89,2)
        for x in np.arange(1.75,length,4.9):
            box(x,-1.31,center,.16,1.15,w+.10,1)
        for x in (1.16,length-1.16):
            box(x,-3.62,center,2.15,6.94,w+.62,0)
            box(x,-1.99,center,2.81,.71,w+.93,3)
        # 支承・横梁・下部の柱。下端を地形に合わせ、波の中まで埋める。
        for x in np.arange(1,spans)*step:
            box(x,-2.13,center,1.72,.46,w-.85,7)
            box(x,-2.56,center,2.59,.78,w-.32,0)
            box(x,-3.01,center,2.36,.26,w-2.26,0)
            for z in (left+1.31,right-1.31):
                box(x,-2.993,z,.864,.108,.228,9)
                lamps.append((*(start+np.array([x,-3.15,z])@transform),1.,.727,.421,.78,0.))
            for z in (center-w*.237,center+w*.237):
                point=start+x*north+z*across
                base = float(ground(np.array([point[0]]),np.array([point[2]]))[0])-point[1]-.54
                if base < -3.05:
                    footings.append((point[0],point[2],axis[0],axis[2]))
                    box(x,.5*(base-3.),z,1.94,-base-3.,2.61,0)
                    box(x,-3.51,z,2.12,1.18,3.05,0)
                    box(x,base+.56,z,2.39,1.32,3.43,0)
        arr = np.array(parts)
        local = arr[:,None,:3] + unit[None,:,:]*arr[:,None,3:6]
        positions.append((local.reshape(-1,3)@transform+start).astype("f4"))
        normal = flat@np.linalg.inv(transform).T
        normal /= np.linalg.norm(normal,axis=1,keepdims=True)
        normals.append(np.tile(normal.astype("f4"),(len(parts),1)))
        material.append(np.repeat(arr[:,6].astype(int),24))
    if not positions:
        return None, None
    pos = np.concatenate(positions)
    ids = np.concatenate(material)
    color, smat = np.array(SURFACES,"u1")[ids].transpose(1,0,2)
    idx = ((np.arange(len(pos)//4,dtype="u4")*4)[:,None]+np.array([0,1,2,0,2,3],"u4")).ravel()
    d = dict(name=NAME,layer=6,texture=0,pos=pos,nor=np.concatenate(normals),idx=idx,
             footings=np.array(footings,"f4").reshape(-1,4),
             col=color.copy(),smat=smat.copy(),slit=None,feat=None,feat_u=None,uv=None,
             bmin=pos.min(axis=0),bmax=pos.max(axis=0))
    return d,np.array(lamps,"f4")
