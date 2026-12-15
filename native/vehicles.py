"""札幌の車両。写真から復元済みの位置と寸法に、近くで見える曲面と灯火を加える。

東・上・南の描画座標を使用。車体の原点はタイヤ 4 本の接地点の中心。
車体座標 x は前、y は上、z は右。型ごとに共通の形を 1 回だけ GPU に送る。
"""

from functools import lru_cache
from math import cos, pi, sin

import moderngl
import numpy as np


NAME = "車両（写真から立体化）"
# 代表寸法（全長・幅・タイヤ半径・車軸から車端・窓の下・車高・ガラスの前後端と屋根端）。
TYPES = (
    (3.5,1.5,.31,.78,.95,1.68, -.47,.30,-.45,.20),  # 軽
    (4.5,1.8,.31,.78,1.,1.74, -.47,.25,-.44,.11),  # ミニバン
    (4.2,1.7,.31,.78,.92,1.5, -.46,.17,-.40,.03),  # ハッチバック
    (4.5,1.8,.31,.78,.90,1.43, -.31,.17,-.21,.04),  # セダン
    (7.1,2.2,.42,1.15,1.55,2.35, -.0,.48,.0,.43),  # トラック
    (10.6,2.45,.48,2.,1.55,3.05, -.5,.5,-.5,.5),  # バス
)


def identify(d, tag_vertices=True):
    """tools/models.vehicle の順序を検証して向き・寸法・下の路面の傾斜を復元。

    元データの頂点や衝突用の形は変えない。構造が違う地図では元の車両をそのまま描く。
    """
    c, p = d["col"], d["pos"]
    if c is None or d["uv"] is not None or not len(p):
        return None
    at = np.flatnonzero((c[:,3]==254) & (c[:,0]==255) & (c[:,1]==250) & (c[:,2]==232))
    if not len(at) or len(at)%8:
        return None
    at = at.reshape(-1,8)
    if not np.array_equal(at, at[:,:1]+[0,1,2,3,8,9,10,11]):
        return None
    end = at[:,0]+20
    start = np.r_[0,end[:-1]]
    size = end-start
    if end[-1]!=len(p) or np.any((size<292) | (size>344)):
        return None
    # 各車の最後は車輪 4 本（各 50 頂点）と灯具（20 頂点）。
    hubs = end[:,None] - 220 + np.arange(4)*50
    if not np.all(c[hubs,:3] == (24,24,26)) or not np.all(c[end-16,:3] == (214,26,22)):
        return None
    wheels = p[hubs]
    center = wheels.mean(axis=1)
    diff = p[end-20] - p[end-16]
    length = np.linalg.norm(diff[:,::2],axis=1)
    width = np.linalg.norm((wheels[:,0]-wheels[:,1])[:,::2],axis=1)-.03
    if np.any((length<3.20) | (length>12.06) | (width<1.4) | (width>2.55)):
        return None
    direction = diff[:,::2]/length[:,None]
    passenger = length < 5.55
    length += np.where(passenger,.006,-.024)
    base = np.sum((p[start+36]-center)[:,::2]*direction,axis=1)/length
    kind = np.select((length<3.75,passenger & (base>-.37),
                      passenger & (np.abs(base+.47)<.005),passenger,length<8.8),(0,3,1,2,4),5)
    shapes = np.asarray(TYPES,dtype="f4")[kind]
    center[:,1] -= shapes[:,2]
    # 4 点の接地面を最小二乗平面で近似。局所的な縁石の影響を抑える。
    y = wheels[:,:,1]
    slope = .5*((y[:,2]+y[:,3]) - (y[:,0]+y[:,1])) / (length-2.*shapes[:,3])
    bank = .5*((y[:,0]+y[:,2]) - (y[:,1]+y[:,3])) / (width+.03)
    body = c[start+16,:3] / 255.
    if d.get("slit") is not None:
        sky = d["slit"][start[:,None] + np.arange(16,36)].mean(axis=1)/255.
    else:
        sky = np.tile([.16,.16,.14,.58],(len(length),1))
    rows = np.column_stack((center, direction, length/shapes[:,0], width/shapes[:,1],
                            slope.clip(-.14,.14), body, bank.clip(-.115,.115), sky)).astype("f4")
    if not np.isfinite(rows).all():
        return None
    if tag_vertices:
        d["uv"] = np.repeat(center[:,::2],size,axis=0)
    return kind,rows


def align_glow(cars, glow):
    """前照灯と尾灯の光点を、車体の左右のレンズに寄せる。順序・位置が合わなければ無変更。"""
    if cars is None or glow is None:
        return
    kind, data = cars
    ids = np.flatnonzero(np.isclose(glow[:,6],.55) | np.isclose(glow[:,6],.4))
    if len(ids) != 4*len(data):
        return
    ids = ids.reshape(-1,4)
    if not np.allclose(glow[ids,6],(.55,.55,.4,.4)):
        return
    center, front = data[:,:3],data[:,3:5]
    if np.max(np.linalg.norm(glow[ids,:3].mean(axis=1)[:,::2]-center[:,::2],axis=1)) > .65:
        return
    right = np.column_stack((-front[:,1],front[:,0]))
    dims = np.asarray(TYPES)[kind]
    for i in range(4):
        x = (1 if i<2 else -1) * (dims[:,0]*.5+.035)*data[:,5]
        z = (1 if i%2==0 else -1)*(dims[:,1]*.5-.248)*data[:,6]
        xy = center[:,::2]+front*x[:,None]+right*z[:,None]
        elevation = np.where(kind<4,.638,np.where(kind==4,.719,.80))
        y = center[:,1]+elevation+data[:,7]*x+data[:,11]*z+(.0 if i<2 else .068)
        glow[ids[:,i],:3] = np.column_stack((xy[:,0],y,xy[:,1]))

# 頂点色、粗さ、正面の反射率、金属度、塗装色を使う比率、局所的な天空率。
_PAINT = ((1.,1.,1.,1.),.217,.048,.094,1.,1.)
_SEAL = ((.077,.085,.095,1.),.62,.033,.0,.0,.82)
_TRIM = ((.218,.235,.255,1.),.36,.05,.51,.0,.9)
_METAL = ((.71,.74,.77,1.),.178,.245,.86,.0,1.)
_GLASS = ((.082,.121,.173,1.),.079,.07,.0,.0,.9)
_RUBBER = ((.116,.123,.133,1.),.78,.035,.0,.0,.72)
_DISC = ((.28,.285,.29,1.),.515,.174,.57,.0,.69)
_LENS = ((.35,.46,.57,1.),.147,.068,.0,.0,1.)
_LED = ((1.,.979,.912,254./255.),.18,.054,.12,.0,1.)
_RED = ((.82,.028,.014,254./255.),.21,.049,.07,.0,1.)
_TAIL = ((.498,.021,.018,1.),.204,.043,.0,.0,.93)
_PLATE = ((.805,.845,.822,1.),.539,.044,.06,.0,.85)


class _Body:
    def __init__(self):
        self.vertices, self.indices = [], []

    def vertex(self,p,n,mat):
        rgb,rough,f0,metal,body,ao = mat
        self.vertices.append((*p,*n,*rgb,body,ao,rough,f0,metal,0.))
        return len(self.vertices)-1

    def quad(self, points, normal, material):
        a,b,c,d = (self.vertex(p,normal,material) for p in points)
        self.indices.extend((a,b,c,a,c,d))

    def box(self, x, y, z, length, height, width, mat):
        dx,dy,dz = .5*length,.5*height,.5*width
        for s in (-1,1):
            self.quad([(x+s*dx,y+j*dy,z+k*dz) for j,k in _CYCLE], (s,0,0), mat)
            self.quad([(x+i*dx,y+s*dy,z+k*dz) for i,k in _CYCLE], (0,s,0), mat)
            self.quad([(x+i*dx,y+j*dy,z+s*dz) for i,j in _CYCLE], (0,0,s), mat)

    def join(self, a, b):
        for k in range(len(a)):
            self.indices.extend((a[k-1],a[k],b[k],a[k-1],b[k],b[k-1]))

    def cap(self, points, normal, mat):
        ring = [self.vertex(p,normal,mat) for p in points]
        for i in range(2,len(ring)):
            self.indices.extend((ring[0],ring[i-1],ring[i]))

    def shell(self, bands, mat, cap=True):
        """車体を高さごとの丸角の断面で覆う。縁の曲面で周囲の景色の反射を連続させる。"""
        prev = None
        for j,(y,tail,nose,w,r) in enumerate(bands):
            a,b = bands[max(0,j-1)],bands[min(j+1,len(bands)-1)]
            span = max(b[0]-a[0],.0001)
            coords, ring = [], []
            for sx,sz,dx,dz in _ROUND:
                x = (nose-r if sx>0 else tail+r) + dx*r
                z = sz*(w-r) + dz*r
                k = 2 if sx>0 else 1
                dy = -((b[k]-a[k])*dx + (b[3]-a[3])*abs(dz))/span
                # 大きな窓やボンネットにもわずかなふくらみをつける。
                normal = (dx+sx*.058, dy, dz+sz*.065)
                coords.append((x,y,z))
                ring.append(self.vertex(coords[-1],normal,mat))
            if prev:
                self.join(prev,ring)
            prev = ring
        if cap:
            self.cap(coords,(0,1,0),mat)

    def wheel(self, x, w, radius, side, axle_count):
        # 側面、トレッド、リム、ローター、スポークは別々の材質。タイヤは角を丸める。
        def at(c,s,r,z):
            return (x+c*r*radius,radius+s*r*radius,side*(w+z))

        def band(samples, mat):
            prev = None
            for r,z,radial,axial in samples:
                ring = [self.vertex(at(c,s,r,z),(radial*c,radial*s,side*axial),mat) for c,s in _CIRCLE]
                if prev:
                    self.join(prev,ring)
                prev = ring

        self.cap([at(c,s,1.095,.004) for c,s in _CIRCLE[:13]],(0,0,side),_SEAL)
        band(((.56,.021,-.7,1.),(.71,.038,-.1,1.),(.89,.038,.18,1.),
              (.978,.019,.87,.5),(1.,-.009,1.,0.),(1.,-.177,1.,0.),(.915,-.208,.28,-1.)),_RUBBER)
        band(((.575,.032,-1.,.2),(.615,.041,.11,1.),(.637,.027,.8,.7)),_METAL)
        self.cap([at(c,s,.589,.017) for c,s in _CIRCLE],(0,0,side),_DISC)
        for i in range(axle_count):
            angle = 2*pi*i/axle_count
            spoke = [at(cos(angle+da),sin(angle+da),r,z)
                     for da,r,z in ((-.32,.12,.042),(.32,.12,.042),(.156,.598,.035),(-.084,.598,.035))]
            self.quad(spoke,(.28*cos(angle),.28*sin(angle),side),_METAL)
        self.cap([at(c,s,.192,.045) for c,s in _CIRCLE],(0,0,side),_TRIM)
        self.cap([at(c,s,.111,.048) for c,s in _CIRCLE],(0,0,side),_METAL)

    def lights(self, half, w, y, belt, large):
        # LED とその周りの鏡面、ガラスのカバーは別々の面。端を角に沿って回り込ませる。
        def across(points, mat, s=1, inset=.0, side=1):
            def surface(z,h):
                # 沿わせる部分は車体の幅・バンパーとボンネットの曲率に合わせる。
                radius = .129 if large else .195
                bend = min(.97, max(.0,abs(z)-w+radius)/radius)
                nx = (1.-bend*bend)**.5
                rise = max(.0, y+h-.612)
                pitch = .0 if large else (.079 if s>0 else .033)/(belt-.732)
                taper = rise*pitch
                x = half + inset - radius*(1.-nx) - taper
                normal = (s*nx, pitch*min(1.,rise*40.)+.026,side*(bend+.053))
                return self.vertex((s*x,y+h,z*side),normal,mat)

            if len(points)==4 and max(z for z,h in points)>w-.19:
                a,b,c,d = points
                prev = None
                for i in range(9):
                    f = i/8.
                    edge = tuple(surface(p[0]+(q[0]-p[0])*f, p[1]+(q[1]-p[1])*f)
                                 for p,q in ((a,b),(d,c)))
                    if prev:
                        self.indices.extend((prev[0],prev[1],edge[1],prev[0],edge[1],edge[0]))
                    prev = edge
            else:
                ring = [surface(z,h) for z,h in points]
                for i in range(2,len(ring)):
                    self.indices.extend((ring[0],ring[i-1],ring[i]))

        t = w-.441
        u = w-.043
        for side in (-1,1):
            across([(t,-.081),(u,-.064),(u,.12),(t+.029,.078)],_SEAL,1,.023,side)
            across([(t+.023,-.063),(u-.019,-.047),(u-.015,.099),(t+.036,.06)],_LENS,1,.032,side)
            # 内外 2 枚の円形の投光レンズ。上端の帯は眉のように斜めに曲がる。
            center = w-.248
            for z in (center-.078,center+.067):
                for r,mat,inset in ((.066,_SEAL,.037),(.052,_METAL,.04),(.038,_LED,.044)):
                    across([(z+c*r,-.004+s*r) for c,s in _CIRCLE[::2]],mat,1,inset,side)
            across([(t+.02,.054),(u,.089),(u,.121),(t+.028,.076)],_LED,1,.047,side)
            across([(u-.018,.093),(u-.038,-.029),(u-.021,-.028),(u,.095)],_LED,1,.05,side)
            across([(t-.031,.003),(u,.012),(u,.175),(t-.089,.139)],_TAIL,-1,.037,side)
            across([(t-.049,.09),(u-.017,.123),(u-.017,.159),(t-.064,.119)],_RED,-1,.041,side)
            across([(t-.017,.025),(u-.021,.032),(u-.019,.047),(t-.028,.045)],_RED,-1,.04,side)
            across([(t-.011,.046),(t+.143,.052),(t+.143,.084),(t-.018,.074)],_LENS,-1,.042,side)
            # バンパーの左右の小さな吸気口
            across([(t-.011,-.303),(u-.143,-.281),(u-.078,-.128),(t-.04,-.132)],_SEAL,1,.007,side)
            across([(t+.017,-.271),(u-.142,-.256),(u-.128,-.242),(t+.017,-.254)],_METAL,1,.009,side)
        t -= .012
        across([(-t,.087),(t,.087),(t-.031,-.067),(-t+.031,-.067)],_TRIM,1,.012)
        across([(-t+.012,.075),(t-.012,.075),(t-.048,-.055),(-t+.048,-.055)],_SEAL,1,.017)
        for k in range(3):
            self.box(half+.021,y+(k-1)*.039,.0,.009,.008,t*2.-.069,_TRIM)
        # 下の開口とバンパー。実在の登録番号やメーカーの印は描かない。
        across([(-t+.048,-.122),(t-.048,-.122),(t+.011,-.304),(-t-.011,-.304)],_SEAL,1,.002)
        for k in range(4):
            self.box(half+.007,y-.268+k*.039,.0,.012,.008,t*2.-.061,_TRIM)
        for sign in (-1,1):
            self.box(sign*(half+.016),y-.184,.0,.028,.19,.355,_TRIM)
            self.box(sign*(half+.032),y-.184,.0,.009,.151,.327,_PLATE)
        if large:
            self.box(half-.036,y+.41,.0,.041,.175,w*1.1,_SEAL)
            for k in range(3):
                self.box(half-.012,y+.36+k*.05,.0,.01,.015,w*1.05,_TRIM)

    def window(self, lower, upper, pillars):
        # 下端と上端の形を合わせてピラーとドアの境を張る。
        y0,x0,x1,w0,r0 = lower
        y1,x2,x3,w1,r1 = upper
        # 前後の窓の中央をわずかに前へ出し、角の柱は塗装色の曲面にする。
        for side in (-1,1):
            a,b = (x0,x2) if side < 0 else (x1,x3)
            for t in (-1,1):
                prev = None
                for j in range(5):
                    az = j*pi/8
                    dx,dz = cos(az)*side, sin(az)*t
                    normal = (dx,((a-b)*dx+(w0-w1)*abs(dz))/(y1-y0),dz)
                    edge = (self.vertex((a+r0*(dx-side),y0,t*w0+r0*(dz-t)),normal,_PAINT),
                            self.vertex((b+r1*(dx-side),y1,t*w1+r1*(dz-t)),normal,_PAINT))
                    if prev:
                        self.indices.extend((prev[0],prev[1],edge[1],prev[0],edge[1],edge[0]))
                    prev = edge
            bottom,top = w0-r0,w1-r1
            def point(u,t):
                x = a+(b-a)*t+side*.035*(1.-u*u)
                return (x,y0+t*(y1-y0),u*(bottom+t*(top-bottom)))

            for u0,u1 in zip(np.linspace(-1.,1.,9)[:-1],np.linspace(-1.,1.,9)[1:]):
                for lo,hi,mat in ((0.,.038,_SEAL),(.038,.955,_GLASS),(.955,1.,_SEAL)):
                    vs = []
                    for u,t in ((u0,lo),(u1,lo),(u1,hi),(u0,hi)):
                        n = (side,side*(a-b)/(y1-y0),u*.112)
                        vs.append(self.vertex(point(u,t),n,mat))
                    i,j,k,l = vs
                    self.indices.extend((i,j,k,i,k,l))
            normal = (0,(w0-w1)/(y1-y0),side)
            self.quad([(x0+r0,y0,side*w0),(x1-r0,y0,side*w0),
                       (x3-r1,y1,side*w1),(x2+r1,y1,side*w1)],normal,_GLASS)
            for t in pillars:
                thick = .026 if t in (0.,1.) else .042
                low = (1.-t)*(x0+r0)+t*(x1-r0)
                high = (1.-t)*(x2+r1)+t*(x3-r1)
                self.quad([(low-thick,y0,side*(w0+.007)),(low+thick,y0,side*(w0+.007)),
                           (high+thick,y1,side*(w1+.007)),(high-thick,y1,side*(w1+.007))],normal,_SEAL)
            self.box((x0+x1)*.5,y0+.009,side*(w0+.011),x1-x0-2*r0,.022,.018,_METAL)
            self.box((x2+x3)*.5,y1-.008,side*(w1+.005),x3-x2-2*r1,.018,.016,_SEAL)

    def mirror(self,x,y,w,side):
        self.box(x,y-.039,side*(w+.045),.083,.039,.14,_SEAL)
        prev = None
        for dx,r,mat in ((-.06,.77,_SEAL),(-.042,1.,_SEAL),(.013,.97,_PAINT),(.065,.56,_PAINT),(.078,.082,_PAINT)):
            coords = [(x+dx,y+c*.063*r,side*(w+.135+s*.103*r)) for c,s in _CIRCLE[::2]]
            edge = [self.vertex(p,(dx*11.,c,side*s),mat) for p,(c,s) in zip(coords,_CIRCLE[::2])]
            if prev:
                self.join(prev,edge)
            else:
                self.cap(coords,(-1.,.0,.0),_LENS)
            prev = edge
        self.cap(coords,(1.,.0,.0),_PAINT)

    def passenger(self, spec):
        length,width,r,inch,belt,roof,c0,c1,t0,t1 = spec
        h,w = length/2,width/2
        self.shell(((.161,-h+.128,h-.127,w-.065,.226),
                    (.292,-h+.014,h-.023,w-.028,.223),
                    (.368,-h,h,w-.008,.209),
                    (.612,-h,h,w,.192),
                    (belt-.12,-h+.033,h-.079,w-.009,.167),
                    (belt-.042,-h+.064,h-.157,w-.031,.149),
                    (belt,-h+.16,h-.295,w-.052,.126)),_PAINT)
        x0,x1,x2,x3 = c0*length,c1*length,t0*length,t1*length
        self.window((belt,x0,x1,w-.05,.111),(roof-.068,x2,x3,w-.143,.101),(0.,.483,1.))
        self.shell(((roof-.068,x2,x3,w-.143,.106),
                    (roof-.033,x2+.012,x3-.028,w-.163,.127),
                    (roof,x2+.117,x3-.139,w-.231,.152)),_PAINT)
        for side in (-1,1):
            self.mirror(x1-.138,belt+.073,w,side)
            # ドアの継ぎ目、取っ手、サイドシル。
            self.box(.0,.214,side*(w-.024),length-2*inch-.47,.078,.05,_TRIM)
            for frac in (.14,.57):
                self.box(x0+frac*(x1-x0),belt-.139,side*(w-.002),.142,.027,.03,_METAL)
            for frac in (.485,.953):
                x = x0+frac*(x1-x0)
                points = ((.246,w-.043),(.38,w-.004),(.61,w+.003),(belt-.123,w-.006),(belt,w-.046))
                for (a,za),(b,zb) in zip(points,points[1:]):
                    self.quad([(x-.004,a,side*za),(x+.004,a,side*za),
                               (x+.004,b,side*zb),(x-.004,b,side*zb)],(0,0,side),_SEAL)
            if roof>1.6:
                self.box((x2+x3)*.5,roof+.014,side*(w-.251),x3-x2-.396,.03,.046,_TRIM)
            # ワイパーと、ボンネットの両側を走る細い継ぎ目。
            self.box(x1-.019,belt+.034,side*w*.405,.063,.019,w*.69,_SEAL)
            self.box((x1+h-.307)*.5,belt+.002,side*w*.713,h-.307-x1,.003,.007,_TRIM)
        self.lights(h,w,.638,belt,False)

    def heavy(self,spec,bus):
        length,width,r,inch,belt,roof,*_ = spec
        h,w = length/2,width/2
        self.box(0,.389,0,length-.38,.255,width-.174,_TRIM)
        if bus:
            self.shell(((.346,-h+.03,h-.03,w-.03,.129),(.53,-h,h,w,.124),(belt,-h,h,w,.124)),_PAINT)
            self.window((belt,-h,h,w,.114),(2.5,-h,h,w,.114),np.linspace(0.,1.,9))
            self.shell(((2.5,-h,h,w,.124),(2.83,-h+.032,h-.033,w-.013,.132),
                        (roof,-h+.197,h-.201,w-.106,.184)),_PAINT)
            self.box(-.81,roof+.052,0.,2.28,.124,1.41,_TRIM)
            for side in (-1,1):
                for y in (1.14,1.29):
                    self.box(0.,y,side*(w+.006),length-.31,.061,.01,_TRIM)
            self.box(h+.019,2.34,0.,.034,.266,width*.726,_SEAL)
        else:
            self.box(-1.,1.686,0.,length-2.,2.15,width,_PAINT)
            self.shell(((.403,h-1.91,h-.03,w-.046,.119),(.616,h-1.91,h,w-.03,.14),
                        (belt,h-1.91,h-.075,w-.03,.111)),_PAINT)
            self.window((belt,h-1.9,h-.075,w-.034,.114),(roof-.08,h-1.83,h-.47,w-.075,.102),(0.,1.))
            self.shell(((roof-.08,h-1.83,h-.47,w-.075,.106),
                        (roof,h-1.72,h-.599,w-.125,.121)),_PAINT)
            for side in (-1,1):
                for y in (.68,2.701):
                    self.box(-1.,y,side*(w+.002),length-2.,.069,.034,_METAL)
                self.box(-h-.018,1.677,side*w*.42,.028,2.115,.038,_TRIM)
                for x in np.linspace(-h+.035,h-2.035,21):
                    self.box(x,1.682,side*(w+.006),.026,2.013,.026,_PAINT)
        for side in (-1,1):
            self.mirror(h-.36,belt+.138,w,side)
        self.lights(h,w,.80 if bus else .719,belt,True)

    def arrays(self):
        vertices = np.asarray(self.vertices,dtype="f4")
        vertices[:,3:6] /= np.linalg.norm(vertices[:,3:6],axis=1,keepdims=True)
        return vertices, np.asarray(self.indices,dtype="u4")


_CYCLE = ((-1,-1),(1,-1),(1,1),(-1,1))
_CIRCLE = [(cos(i*pi/12),sin(i*pi/12)) for i in range(24)]
_ROUND = [(sx,sz,cos((j+i/4)*pi*.5),sin((j+i/4)*pi*.5))
          for j,(sx,sz) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))) for i in range(5)]


@lru_cache(maxsize=len(TYPES))
def model(kind):
    spec = TYPES[kind]
    length,width,r,inch = spec[:4]
    body = _Body()
    if kind < 4:
        body.passenger(spec)
    else:
        body.heavy(spec,kind==5)
    for side in (-1,1):
        for x in (-1,1):
            body.wheel(x*(length*.5-inch),width*.5,r,side,5 if kind<4 else 8)
    return body.arrays()


# 通常の街並みと、太陽・月の影で同じ配置と傾きを使う。
VERTEX = """
layout(location=7) in vec4 aCarPos;   // 中心 xyz と進行方向の x
layout(location=8) in vec4 aCarScale; // 進行方向の z、長さ・幅の倍率、路面の勾配
layout(location=9) in vec4 aCarTint;  // 車の色と、進行方向に対する左右の傾き
uniform int uCarMode;                 // -1 元の遠景から近くの車を除外、0 通常、1 近景用の形
uniform vec3 uCarCircle;
bool nearby(vec2 center) {
    vec2 d = center-uCarCircle.xy;
    return dot(d,d)<uCarCircle.z;
}
mat2 vehicleAxes() {
    return mat2(aCarPos.w,aCarScale.x,-aCarScale.x,aCarPos.w);
}
vec3 vehiclePosition(vec3 p) {
    vec2 offset = p.xz*aCarScale.yz;
    p.xz = vehicleAxes()*offset;
    p.y += dot(offset,vec2(aCarScale.w,aCarTint.w));
    return aCarPos.xyz+p;
}
vec3 vehicleNormal(vec3 n) {
    n.xz = vehicleAxes()*(n.xz/aCarScale.yz - n.y*vec2(aCarScale.w,aCarTint.w));
    return normalize(n);
}
"""


class Fleet:
    """近景だけを型ごとにまとめて描画する。全天の大きな影と当たり判定は元の形状。"""
    def __init__(self, r, cars):
        self.kind, self.rows = cars
        self.buffers = []
        self.models = {}
        self.circle = None
        self.active = []
        self.occluders = np.zeros((12,8),dtype="f4")
        self.contacts = 0
        for k in np.unique(self.kind):
            vertices, indices = model(int(k))
            v = r.ctx.buffer(vertices)
            ib = r.ctx.buffer(indices)
            batch = r.ctx.buffer(reserve=int(np.sum(self.kind==k))*self.rows.strides[0],dynamic=True)
            main = r.ctx.vertex_array(r.prog_main,[
                (v,"3f 3f 4f 2f 4f","aPos","aNor","aCol","aUv","aMat"),
                (batch,"4f 4f 4f 4f /i","aCarPos","aCarScale","aCarTint","aSky")],ib)
            shadow = r.ctx.vertex_array(r.prog_depth,[
                (v,"3f 52x","aPos"),
                (batch,"4f 4f 4f 16x /i","aCarPos","aCarScale","aCarTint")],ib)
            self.buffers.extend((main,shadow,batch,ib,v))
            self.models[k] = main,shadow,batch

    def release(self):
        for b in self.buffers:
            b.release()

    def update(self, eye, quality, lens):
        # 奥の車はファイルの形を使う。分岐は個々の三角形でなく車の中心で決める。
        limit = (52.,72.,103.,132.,155.)[quality]*min(2.,lens**.5)
        y = round(float(eye[1])/8.)*8.
        radius = max(0.,limit**2 - max(.0,y-16.)**2)
        center = np.round(eye[::2]/4.)*4.
        circle = (float(center[0]),float(center[1]),float(radius))
        if self.circle == circle:
            return
        self.circle = circle
        self.active.clear()
        self.contacts = 0
        if not radius:
            return
        d = self.rows[:,[0,2]] - np.asarray(center,dtype="f4")
        d2 = np.sum(d*d,axis=1)
        close = d2 < radius
        # 街路の三角形より小さいタイヤの接地部には、車体の底面と車軸から近接影を補う。
        ids = np.flatnonzero((d2<33.**2) & close)
        if len(ids):
            ids = ids[np.argsort(d2[ids])[:len(self.occluders)]]
            self.contacts = len(ids)
            car = self.rows[ids]
            dims = np.asarray(TYPES)[self.kind[ids]]
            self.occluders[:self.contacts] = np.column_stack((
                car[:,[0,2,3,4]], .5*car[:,5:7]*dims[:,:2], car[:,5]*dims[:,3], car[:,1]))
        for k,(main,shadow,batch) in self.models.items():
            selected = self.rows[close & (self.kind==k)]
            if len(selected):
                batch.write(selected)
                self.active.append((main,shadow,len(selected)))

    def begin(self, program):
        program["uCarMode"].value = -1
        program["uCarCircle"].value = self.circle

    def finish(self, program, depth=False):
        program["uCarMode"].value = 1
        if not depth:
            program["uHas"].value = (1.,1.,1.,0.)
            program["uHasSurf"].value = (1.,1.)
        for main,shadow,n in self.active:
            (shadow if depth else main).render(moderngl.TRIANGLES,instances=n)
        program["uCarMode"].value = 0
