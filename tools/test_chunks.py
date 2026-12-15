"""Check that the sequential and parallel TM3D paths preserve the exact same order."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tm3d import Heightfield, Mesh, Surface, TM3DFile, View


class ChunkLoading(unittest.TestCase):
    def example(self):
        t = TM3DFile(origin=(43.,141.,17.))
        rng = np.random.default_rng(260)
        t.meta = {"name":"札幌", "style":{"ground_mat":2}}
        t.textures[2] = (2,b"image data")
        for i in range(38):
            vert = rng.random((3*(1+i),3),dtype="f")
            t.meshes.append(Mesh(f"地物 {i}",1,vert,np.arange(len(vert),dtype=np.uint32)))
            t.surfaces.append(Surface(i,light=rng.integers(0,256,(len(vert),4),np.uint8)))
        t.heightfields.append(Heightfield((0.,0.,3.,2.),rng.random((4,6),dtype="f")))
        t.pois = [{"id":1,"name":"駅"}]
        t.pins = [{"id":2,"name":"撮影地点"}]
        t.views = [View(i,1,4,4,(0,0,1,1),b"fake image data") for i in [1,2,3]]
        return t

    def test_round_trip(self):
        with TemporaryDirectory() as directory:
            source = Path(directory)/"札幌.tm3d"
            out = Path(directory)/"output.tm3d"
            self.example().save(source)
            for n in [1,2,6]:
                with self.subTest(workers=n):
                    t = TM3DFile.load(source,workers=n)
                    t.save(out)
                    self.assertEqual([s.mesh for s in t.surfaces],list(range(38)))
                    self.assertEqual(out.read_bytes(),source.read_bytes())

    def test_crc_and_incomplete_chunks(self):
        with TemporaryDirectory() as directory:
            local = Path(directory)/"partial.tm3d"
            self.example().save(local)
            contents = local.read_bytes()
            for n in [1,4]:
                with self.subTest(workers=n):
                    local.write_bytes(contents[:-1]+bytes([contents[-1]^1]))
                    with self.assertRaisesRegex(ValueError,"CRC"):
                        TM3DFile.load(local,workers=n)
                    local.write_bytes(contents[:-2])
                    with self.assertRaisesRegex(ValueError,"途中"):
                        TM3DFile.load(local,workers=n)


if __name__=="__main__":
    unittest.main()
