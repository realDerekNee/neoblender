"""Offline Combined transfer and fail-closed geometry tests, no Blender or GPU dispatch."""
import unittest
from pathlib import Path
import sys,tempfile
import numpy as np
sys.path.insert(0,'bench/huge')
from plain_output13 import transfer

class Plain(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir='.integrate')
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'frame.film'
        self.pixels=np.arange(3*5*3*4,dtype=np.float32).reshape(3,5,3,4)

    def test_normalization_orientation_and_pass(self):
        self.pixels.tofile(self.path)
        frames=[]
        t=transfer(self.path,5,3,8,frames.append)
        self.assertEqual(len(frames),1)
        np.testing.assert_array_equal(frames[0],self.pixels[::-1,:,0]/8)
        self.assertGreater(t['ms'],0)

    def test_corruption(self):
        self.pixels[0,0,2,3]=np.nan
        self.pixels.tofile(self.path)
        with self.assertRaises(ValueError):transfer(self.path,5,3,8,self.fail)
        with self.assertRaises(ValueError):transfer(self.path,6,3,8,self.fail)
        with self.assertRaises(ValueError):transfer(self.path,5,3,0,self.fail)
if __name__=='__main__':unittest.main()
