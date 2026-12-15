"""Verify BC1 endpoints in the actual packed format. No graphics context is required."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"native"))
import bc1


def decode(buf):
    blocks = np.frombuffer(buf,np.dtype([("ends","<u2",2),("bits","<u4")]))
    bits = blocks["bits"][:,None] >> (2*np.arange(16,dtype=np.uint32)) & 3
    ends = blocks["ends"].astype(np.int32)
    r,g,b = ends>>11,(ends>>5)&63,ends&31
    colors = np.stack([(r<<3)|(r>>2),(g<<2)|(g>>4),(b<<3)|(b>>2)],axis=-1)
    a,b = colors[:,0],colors[:,1]
    palette = np.stack([a,b,(2*a+b)//3,(a+2*b)//3],axis=1)
    if not np.all((ends[:,0]>ends[:,1]) | ((ends[:,0]==ends[:,1]) & (blocks["bits"]==0))):
        raise AssertionError("Expected four-color mode or a constant block")
    return palette[np.arange(len(ends))[:,None],bits]


def error(a,buf):
    h,w,_ = a.shape
    source = a.reshape(h//4,4,w//4,4,3).transpose(0,2,1,3,4).reshape(-1,16,3)
    return np.sum((source-decode(buf))**2,axis=(1,2))


class Textures(unittest.TestCase):
    def test_solid(self):
        for pixel in ([12,33,220],[255,255,255],[0,0,0],[64,64,64]):
            a = np.broadcast_to(np.uint8(pixel),(8,8,3))
            out = decode(bc1._encode_detail(a))
            self.assertLessEqual(np.max(np.abs(out-pixel)),4)

    def test_non_power_of_two_mips_and_fallback(self):
        a = np.random.default_rng(610).integers(0,256,(731,239,3),dtype=np.uint8)
        size = a.shape[1],a.shape[0]
        raw = a.tobytes()
        standard = bc1.encode_mipchain(size,raw)
        with patch.object(bc1,"_accelerator",return_value=None):
            self.assertEqual(standard,bc1.encode_mipchain(size,raw,detail=True))
        enhanced = bc1.encode_mipchain(size,raw,detail=True)
        self.assertEqual(enhanced[-1][:2],(1,1))
        for old,new in zip(standard,enhanced,strict=True):
            w,h,blob = new
            self.assertEqual((w,h),old[:2])
            self.assertEqual(len(blob),8*((w+3)//4)*((h+3)//4))

    def test_error_per_block(self):
        rng = np.random.default_rng(4021)
        for image in [rng.integers(0,256,(244,360,3),dtype=np.uint8),
                      rng.integers(160,183,(92,188,3),dtype=np.uint8)]:
            old = error(image,bc1._encode_rows(image))
            new = error(image,bc1._encode_detail(image))
            self.assertTrue(np.all(new<=old))
            if bc1._accelerator() is not None:
                self.assertLess(new.sum(),old.sum()*.9)

    def test_opposing_colors(self):
        a = np.zeros((4,4,3),np.uint8)
        a[:,:2,0],a[:,2:,2] = 255,255
        old = error(a,bc1._encode_rows(a))
        new = error(a,bc1._encode_detail(a))
        self.assertLessEqual(new[0],old[0])
        if bc1._accelerator() is not None:
            self.assertEqual(new[0],0)


if __name__=="__main__":
    unittest.main()
