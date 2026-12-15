"""札幌の空、水、反射、光源。地図やウィンドウを開かず python tools/test_sapporo_light.py で検査する。"""
from datetime import date, timedelta
import importlib.util
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"native"))
import bake_indirect
import celestial
import eclipses
import foliage
import meteors
import photograph
import reflection_grid
import sapporo_scenes as scenes
import seasons
import star_guide
from tm3d import MeshBuilder, TM3DFile
import vehicles
import water
import wavefield


class Sky(unittest.TestCase):
    def test_catalog(self):
        data = celestial.read_stars()
        self.assertEqual(data.shape,(41487,5))
        self.assertTrue((np.diff(data[:,3])>=0).all())
        self.assertFalse(data.flags.writeable)
        np.testing.assert_allclose(np.linalg.norm(data[:,:3],axis=1),1.,atol=3e-7)
        self.assertEqual(star_guide.NAMES[0],"シリウス")
        self.assertLess(data[0,3],-1.)
        self.assertGreater(data[47,2],.999)
        self.assertLess(star_guide.STAR_COUNT,len(data))

    def test_sapporo(self):
        noon = [celestial.positions(date(2026,m,21),11.6)[0] for m in (3,6,12)]
        # 札幌での南中高度は春分 47°、夏至 70°、冬至 23° 前後。
        np.testing.assert_allclose([math.degrees(math.asin(x[1])) for x in noon],[47,70,23],atol=1.)
        self.assertTrue(all(x[2]>.3 for x in noon))
        day = date(2024,2,29)
        for x,y in zip(celestial.positions(day,24.),celestial.positions(day+timedelta(days=1),0.)):
            np.testing.assert_allclose(x,y,atol=1e-10)
        self.assertGreater(celestial.positions(day,8.)[0][0],.0)
        self.assertLess(celestial.positions(day,16.)[0][0],.0)

    def test_rotation_and_light(self):
        for day in (date(2000,1,1),date(2026,7,5),date(2050,12,31)):
            for hour in (0.,5.11,11.83,15.,17.5,21.,23.99):
                sun = celestial.lighting(day,hour,True)
                self.assertTrue(.0044<sun["sun_size"]<.0049)
                self.assertTrue(.0041<sun["moon_size"]<.0051)
                for key in ("sun","moon","dir"):
                    self.assertAlmostEqual(np.linalg.norm(sun[key]),1.,places=6)
                for key in ("lunar","stars"):
                    m = sun[key]
                    np.testing.assert_allclose(m@m.T,np.eye(3),atol=1e-7)
                    self.assertAlmostEqual(np.linalg.det(m),1.,places=6)
                self.assertEqual(celestial.is_night(day,hour),sun["night"]>.5)
                self.assertGreater(sun["dir"][1],0.)
                self.assertTrue((sun["col"]>=0.).all())
                self.assertTrue(np.isfinite(celestial.planets(day,hour)).all())

    def test_solar_eclipse(self):
        # 札幌の金環日食。表示倍率と照明の計算を分離する。
        day = date(2030,6,1)
        self.assertEqual(celestial.eclipse(day,15.).phase, "")
        self.assertEqual(celestial.eclipse(day,16.).phase, "部分日食")
        hour = 16.+57./60.
        data = celestial.lighting(day,hour)
        event = data["eclipse"]
        self.assertEqual(event.phase,"金環日食")
        self.assertAlmostEqual(event.light,.120,delta=.002)
        self.assertAlmostEqual(np.linalg.norm(event.disk[:3]),1.,places=7)
        natural = celestial.lighting(day,hour,True)
        np.testing.assert_allclose(natural["col"],data["col"])
        self.assertLess(natural["eclipse"].disk[3],event.disk[3])
        self.assertEqual(celestial.eclipse(day,17.+6./60.).phase,"部分日食")
        self.assertEqual(celestial.eclipse(day,18.5).phase,"")

    def test_lunar_eclipse(self):
        day = date(2026,3,3)
        e = celestial.eclipse(day,20.+34./60.)
        self.assertEqual(e.phase,"皆既月食")
        self.assertAlmostEqual(e.moon_light,.026,places=6)
        self.assertEqual(e.light,1.)
        self.assertTrue(np.linalg.norm(e.shadow[:3])+1.+e.shadow[3]<eclipses.SHADOW)
        self.assertEqual(celestial.eclipse(day,19.).phase,"部分月食")
        self.assertEqual(celestial.eclipse(day,21.5).phase,"部分月食")
        self.assertEqual(celestial.eclipse(day,22.75).phase,"半影月食")
        self.assertFalse(celestial.eclipse(day,23.9).phase)

    def test_eclipse_sequences(self):
        self.assertEqual(eclipses.overlap(0.,2.),1.)
        self.assertAlmostEqual(eclipses.overlap(.5,.4),.16)
        self.assertEqual(eclipses.overlap(2.,1.),.0)
        self.assertAlmostEqual(eclipses.overlap(1.,1.),2./3.-math.sqrt(3.)/(2.*math.pi))
        for key in ("annular","bloodmoon"):
            scene = scenes.BY_KEY[key]
            seq = eclipses.SEQUENCES[scene.day]
            self.assertEqual(seq.body,scene.follow)
            ticks = np.arange(481)/480.
            minutes = [seq.minute(t) for t in ticks]
            self.assertTrue(np.all(np.diff(minutes)>0))
            np.testing.assert_allclose([seq.fraction(m) for m in minutes],ticks,atol=1.e-5)
            light = [celestial.eclipse(scene.day,m/60.) for m in minutes]
            self.assertTrue(all(0.<=e.light<=1. and 0.<=e.moon_light<=1. for e in light))
            self.assertTrue(all(celestial.lighting(scene.day,m/60.)[seq.body][1]>.0 for m in minutes))
            self.assertGreater(sum(e.phase==light[240].phase for e in light),80)

    def test_tracking_uses_rendered_directions(self):
        day = date(2026,12,13)
        for key in star_guide.TARGETS:
            v = star_guide.sightline(key,day,.25)
            self.assertAlmostEqual(np.linalg.norm(v),1.,places=6)
        sun = celestial.lighting(day,.25)
        for key,star in (("s0",celestial.read_stars()[0]),("saturn",sun["planets"][4])):
            np.testing.assert_allclose(star_guide.sightline(key,day,.25),sun["stars"]@star[:3],atol=1.e-6)
        self.assertAlmostEqual(math.degrees(math.asin(star_guide.sightline("s47",day,.25)[1])),
                               celestial.LAT,delta=1.)

    def test_scene_parameters(self):
        self.assertEqual(len(scenes.BY_KEY),len(scenes.SCENES))
        for s in scenes.SCENES:
            self.assertIn(s.lens,scenes.LENSES)
            self.assertTrue(0<=s.minute<1440 and 0<=s.clouds<=100 and 0<=s.waves<=200)
            self.assertIn(s.effect,scenes.EFFECTS)
            self.assertIn(s.trails,(0,15,60,120))
        for group in scenes.COLLECTIONS.values():
            self.assertEqual(len(set(group)),len(group))
            self.assertFalse(set(group)-set(scenes.BY_KEY))
        self.assertFalse(set(scenes.BY_KEY)-set().union(*scenes.COLLECTIONS.values()))
        self.assertEqual(scenes.parse_minutes("24:00"),0)
        self.assertEqual(scenes.parse_minutes("17:05"),1025)
        self.assertEqual(scenes.parse_minutes("16.25"),975)
        for invalid in ("24:01","-1:05","02:60","--"):
            with self.assertRaises(ValueError):
                scenes.parse_minutes(invalid)

    def test_street_gallery_follows_loaded_map(self):
        streets = set(scenes.STREET_KEYS)
        self.assertTrue(streets)
        self.assertEqual(len(streets), len(scenes.STREET_SCENES))
        for key in ("city", "all"):
            old = scenes.gallery_keys(key)
            new = scenes.gallery_keys(key, streets=True)
            self.assertEqual(set(new)-set(old), streets)
            self.assertEqual(tuple(k for k in new if k not in streets), old)
        for key in ("sun", "water", "stars"):
            self.assertEqual(scenes.gallery_keys(key), scenes.gallery_keys(key, streets=True))

    def test_shower(self):
        e = meteors.events()
        self.assertFalse(e.flags.writeable)
        self.assertTrue(np.isfinite(e).all())
        self.assertTrue((np.diff(e[:,3])>0.).all())
        self.assertAlmostEqual(e[-1,3],meteors.PERIOD)
        h = np.linalg.norm(e[:,:3]+[0.,meteors.RADIUS,0.],axis=1)-meteors.RADIUS
        self.assertTrue(np.all((h>=104.) & (h<=119.)))
        for key,(_,_,speed) in meteors.SHOWERS.items():
            scene = scenes.BY_KEY[key]
            sky = celestial.lighting(scene.day,scene.minute/60.)
            v = meteors.velocity(key,sky["stars"])
            self.assertLess(v[1],0.)
            self.assertAlmostEqual(np.linalg.norm(v),speed,places=5)

    def test_distant_geometry(self):
        here = Path(__file__).resolve().parents[1]/"native"/"data"
        with (np.load(here/"sapporo_hills.npz") as hills,
              np.load(here/"sapporo_skyline.npz") as skyline):
            np.testing.assert_array_equal(hills["origin"],skyline["origin"])
            self.assertEqual(hills["near"].shape,(1025,1025))
            self.assertEqual(hills["far"].shape,(1537,1537))
            blocks = skyline["blocks"]/skyline["scale"]
            self.assertEqual(blocks.shape[1],7)
            self.assertGreater(len(blocks),400000)
            self.assertTrue(np.isfinite(blocks).all())
            self.assertTrue((blocks[:,3:6]>.0).all())
            self.assertTrue((blocks[:,6]<=math.pi+.001).all())
            self.assertEqual(skyline["density"].shape,(1024,1024))
        with np.load(here/"milky_way.npz") as m:
            self.assertEqual(m["rg"].shape,(2048,4096,2))
        with np.load(here/"canopy.npz") as m:
            self.assertEqual(m["table"].shape,(3,96,96,96))

    def test_seasons(self):
        start = date(2024,1,1)
        table = np.array([seasons.leaf_cycle(start+timedelta(days=i)) for i in range(367)])
        self.assertTrue(((table>=0.) & (table<=1.)).all())
        self.assertLess(np.abs(np.diff(table,axis=0)).max(),.34)
        self.assertEqual(seasons.leaf_cycle(celestial.DEFAULT_DATE),(0.,)*4)
        self.assertEqual(seasons.leaf_cycle(scenes.BY_KEY["spring"].day)[3],1.)
        self.assertEqual(seasons.leaf_cycle(scenes.BY_KEY["autumn"].day)[1],1.)
        self.assertEqual(seasons.leaf_cycle(scenes.BY_KEY["winter"].day)[2],1.)
        layers = foliage.leaf_arrays()
        self.assertEqual(layers.shape,(14,256,256,4))
        coverage = (layers[...,3]>0).mean((1,2))
        self.assertTrue(((coverage>.1)&(coverage<.6)).all())

    def test_sample_pattern(self):
        for count in (1,2,4,8,16,64):
            taps = np.asarray(photograph.offsets(count))
            self.assertEqual(taps.shape,(count,2))
            self.assertLess(np.abs(taps).max(),.5)
            np.testing.assert_allclose(taps.sum(0),0)
            np.testing.assert_allclose(taps[::-1],-taps)
            for k in (0,1):
                self.assertEqual(len(np.unique(taps[:,k])),count)
        for count in (-1,0,3,17):
            with self.assertRaises(ValueError):
                photograph.offsets(count)
        self.assertEqual([photograph.exposure_samples(s) for s in (.0,.125,.5)],[4,16,64])
        for seconds in (-1.,.51,float("nan")):
            with self.assertRaises(ValueError):
                photograph.exposure_samples(seconds)


class TourPlayback(unittest.TestCase):
    def example(self):
        from renderer import Renderer
        from sapporo_tour import Tour
        r = Renderer.__new__(Renderer)
        for key in Tour.FIELDS:
            setattr(r,key,None)
        r.sapporo, r.shader = True, 3
        r.keys, r.wx = {1}, {}
        r.pins_visible = r.star_guide_enabled = r.natural_disks = True
        r.height_at = lambda x,y: 1.8 + .1*x - .06*y
        r.orbit = {"target":[1.,2.,3.]}
        return r, Tour(r)

    def test_cues_and_restore(self):
        from sapporo_tour import CUTS, STARTS, DURATION
        self.assertEqual((len(CUTS),DURATION),(24,114.))
        self.assertEqual(len(STARTS),len(CUTS)+1)
        r,tour = self.example()
        self.assertFalse(r.pins_visible or r.star_guide_enabled or r.natural_disks or r.keys)
        for i,c in enumerate(CUTS):
            tour.seek(STARTS[i])
            for value in (.0,.5,.999):
                tour.seek(STARTS[i]+value*c.length)
                tick = tour.frame(10.)
                self.assertEqual(tour.current.key,c.key)
                self.assertTrue(.0<tick<200.)
                self.assertEqual(r.weather,scenes.BY_KEY[c.key].weather)
                self.assertEqual(r.wx,r.weather_goal())
                self.assertLessEqual(r.lens,12.)
                self.assertEqual(r.mode,"orbit" if scenes.BY_KEY[c.key].distance else "walk")
        tour.close()
        self.assertTrue(r.pins_visible and r.star_guide_enabled and r.natural_disks)
        self.assertEqual(r.orbit,{"target":[1.,2.,3.]})
        self.assertEqual(r.wx,{})
        self.assertTrue(r.shadow_dirty)

    def test_seek_pause_and_skip(self):
        from sapporo_tour import STARTS, DURATION
        r,tour = self.example()
        tour.seek(-1.)
        self.assertEqual(tour.elapsed,.0)
        tour.frame(10.)
        tour.frame(11.)
        self.assertAlmostEqual(tour.elapsed,.12)
        tour.pause(True)
        tour.seek(5.999)
        t = tour.frame(55.)
        self.assertEqual(tour.frame(60.),t)
        tour.advance(1)
        self.assertEqual(tour.elapsed,STARTS[1])
        tour.pause(False)
        tour.frame(89.)
        tour.frame(89.05)
        self.assertAlmostEqual(tour.elapsed,STARTS[1]+.05)
        tour.seek(DURATION+1.)
        self.assertTrue(tour.finished)
        self.assertEqual(tour.elapsed,DURATION)
        tour.advance(-1)
        self.assertEqual(tour.elapsed,STARTS[-3])
        tour.close()

    def test_take_over_tour_position(self):
        from sapporo_tour import CUTS, STARTS
        r,tour = self.example()
        for i,cut in enumerate(CUTS):
            tour.seek(STARTS[i]+cut.length*.88)
            scene = tour.viewpoint()
            self.assertEqual(cut.key,scene.key)
            self.assertTrue(tour.paused)
            self.assertIn(scene.lens,scenes.LENSES)
            self.assertLessEqual(abs((r.night_hour if r.night else r.hour)*60-scene.minute),.5)
            self.assertAlmostEqual(tour.frame(88.),scene.preview_time)
            pose = r.walk if r.mode=="walk" else r.orbit
            scene.position(r)
            target = r.walk if r.mode=="walk" else r.orbit
            for angle in ("pitch","yaw"):
                self.assertAlmostEqual(target[angle],pose[angle])
            name = "pos" if r.mode=="walk" else "target"
            self.assertEqual(pose[name][::2],target[name][::2])
        tour.close()


class Water(unittest.TestCase):
    def test_pond_and_land(self):
        bounds = (0.,0.,18.,18.)
        heights = np.tile(np.linspace(-.1,.3,19),(19,1)).astype("f4")
        original = heights.copy()
        material = np.zeros_like(heights,"u1")
        material[3:8,8:14] = 15
        material[15,3] = 15
        level,mask,planes = water.level_grid(bounds,heights,material,bounds)
        self.assertEqual(int(mask.sum()),30)
        self.assertTrue(mask[14,8] and not mask[3,8])
        np.testing.assert_array_equal(heights,original)
        self.assertEqual(np.ptp(level[mask]),0.)
        np.testing.assert_array_equal(heights[~mask],level[~mask])
        np.testing.assert_allclose(planes[:,4],1.)

    def test_river_flows_downhill(self):
        north = np.linspace(0.,1300.,421)
        east = north*.47
        h = 11.-north*.003+np.cos(east*.031)*2.
        h[23:26] += 18.
        y,dx,dz = water.river_levels(east,north,h)
        self.assertTrue((np.diff(y)<.0).all())
        self.assertTrue(((dx<0.) & (dz>0.)).all())
        self.assertLess(np.max(-np.diff(y)),.2)

    def test_shore_sign(self):
        field = ((2,2),1,bytes([108,108,148,148]),None)
        p = np.array([[1.,0.,-1.5],[1.,0.,-1.],[1.,0.,-.5]])
        d = water.shore_distance(field,(0.,0.,2.,2.),p)
        np.testing.assert_allclose(d,[-1.,0.,1.],atol=.0021)

    def test_reflection_involution(self):
        cam = dict(eye=np.array([30.,3.,23.]),vp=np.eye(4))
        n = np.array([.0,3.,4.,-.5])/5.
        mirror = water.reflected_camera(cam,n,1.)
        back = water.reflected_camera(mirror,n,1.)
        np.testing.assert_allclose(back["eye"],cam["eye"],atol=1.e-9)
        np.testing.assert_allclose(back["vp"],cam["vp"],atol=1.e-9)
        self.assertLess(np.append(mirror["eye"],1.)@n,0.)

    def test_split_preserves_area_and_winding(self):
        for n in (1,6,12,16,20,24):
            coords,tri = water._split_triangle(n)
            self.assertEqual(len(tri),n*n)
            self.assertEqual(len(coords),(n+1)*(n+2)//2)
            np.testing.assert_allclose(coords.sum(1),1.,atol=2.e-7)
            a,b,c = coords[tri].transpose(1,0,2)
            area = np.cross(b-a,c-a)[:,0]
            self.assertGreater(area.min(),0.)
            self.assertAlmostEqual(float(area.sum()),1.,places=5)

    def test_surface_indices(self):
        mask = np.zeros((9,9),bool)
        mask[1:8,1:8]=True
        z,x = np.indices(mask.shape)
        pos = np.stack((x*3.,z*.0,z*3.),axis=-1).reshape(-1,3).astype('f4')
        a = (x+z*9)[:-1,:-1].ravel()
        idx = np.column_stack((a,a+1,a+9, a+9,a+1,a+10)).astype('u4').ravel()
        cells = (np.array([0,192]),np.array([192,192]))
        mesh = dict(pos=pos,idx=idx.copy(),cells=cells,pond_mask=mask)
        order,(ranges,items,centers) = wavefield.group_surface(mesh)
        self.assertEqual(len(items),len(centers))
        np.testing.assert_array_equal(idx,mesh["idx"])
        for start in cells[0]:
            def triangles(arr):
                return sorted(map(tuple,arr[start:start+192].reshape(-1,3)))
            self.assertEqual(triangles(idx),triangles(order))
        for (i,j),batch in zip(ranges,items):
            np.testing.assert_allclose(batch[:,:,:3],pos[order[i:j]].reshape(-1,3,3))
            self.assertTrue(mask.ravel()[order[i:j]].all())
            self.assertTrue((batch[:,:,3].max(1)>0.).all())

    def test_near_and_far_draw_ranges(self):
        self.assertEqual(list(wavefield.subtract([(0,36),(39,6),(60,21)],[(6,12),(15,42),(72,90)])),
                         [(0,6),(12,3),(42,3),(60,12)])
        rng = np.random.default_rng(21)
        for _ in range(75):
            a,b = (np.sort(rng.choice(100,size=12,replace=False)).reshape(-1,2) for _ in range(2))
            runs = [(i,j-i) for i,j in a]
            wanted = {k for i,j in a for k in range(i,j)} - {k for i,j in b for k in range(i,j)}
            new = list(wavefield.subtract(runs,b))
            self.assertEqual([k for start,count in new for k in range(start,start+count)],sorted(wanted))

    def test_wave_gradients(self):
        data,ratio = wavefield.spectrum(64,32)
        self.assertEqual(data.shape,(32,64,64,4))
        h = data[:,:,:,2].astype("f4")
        self.assertTrue(0.<ratio<1.)
        for i,axis in enumerate((2,1)):
            g = np.roll(h,1,axis)-np.roll(h,-1,axis)
            self.assertGreater(np.corrcoef(g.ravel(),data[:,:,:,i].ravel())[0,1],.88)
        # ループの継ぎ目で 1 フレーム分を超える大きな変化がないこと。
        speed = np.abs(np.roll(h,1,0)-h).mean((1,2))
        self.assertLess(speed[0],speed.mean()*1.15)


class GeometryAndLight(unittest.TestCase):
    def test_vehicle_surfaces(self):
        for k in range(len(vehicles.TYPES)):
            v,idx = vehicles.model(k)
            self.assertTrue(np.isfinite(v).all())
            a,b,c = v[idx.reshape(-1,3),:3].transpose(1,0,2)
            self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1e-8)
            np.testing.assert_allclose(np.linalg.norm(v[:,3:6],axis=1),1.,atol=2.e-7)

    def test_tree_volume_exact_packing(self):
        data = reflection_grid._canopy()
        with np.load(Path(reflection_grid.__file__).parent/"data"/"canopy.npz") as f:
            original = f["table"]
        for i,tree in enumerate(original):
            decoded = data.astype("u4").ravel() >> (8*i)
            np.testing.assert_array_equal(decoded%256,tree.ravel())

    def test_hemispheres(self):
        d = bake_indirect.disk_samples(2048)
        np.testing.assert_allclose(np.linalg.norm(d,axis=1),1.,atol=1.e-6)
        self.assertAlmostEqual(float(d[:,2].mean()),2./3.,places=5)
        n = np.vstack((d,-d,[[0.,0.,1.],[0.,0.,-1.]]))
        u,v = bake_indirect.frame(n)
        np.testing.assert_allclose(np.cross(u,v),n,atol=3.e-7)

    @unittest.skipUnless(importlib.util.find_spec("embreex"),"反射光の計算には embreex が必要")
    def test_covered_and_uncovered_surfaces(self):
        m = MeshBuilder("屋根",1)
        m.quad((-9,-9,2),(9,-9,2),(9,9,2),(-9,9,2),(0,0,1),(214,70,38,255))
        for x in (0,50):
            m.quad((x,0,0),(x+1,0,0),(x+1,1,0),(x,1,0),(0,0,1),(160,160,160,255))
        scene = TM3DFile((43.068,141.3508,18.),meshes=[m.build()])
        with TemporaryDirectory() as cache:
            light = bake_indirect.bake(scene,128,workers=2,cache=cache,log=lambda *a:None)
            cached = bake_indirect.bake(scene,128,workers=1,cache=cache,log=lambda *a:None)
            np.testing.assert_array_equal(light[0],cached[0])
            self.assertLess(light[0][4,3],24)
            self.assertGreater(light[0][4,0],light[0][4,2]*3)
            self.assertGreater(light[0][-1,3],247)


if __name__ == "__main__":
    unittest.main()
