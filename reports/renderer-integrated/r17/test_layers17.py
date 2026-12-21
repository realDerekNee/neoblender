from pathlib import Path
import json,os,unittest,tempfile
from unittest.mock import patch
from layer_guard17 import accept, register
class LayerTest(unittest.TestCase):
    def setUp(self):
        self.permitted={'exec /x/a 12 17431 3 live':'primary','exec /x/b 70 17431 3 live':'rim',
                       'exec /x/b 12 17431 3 live':'rim'}
        self.seen={};self.frame=set()
    def record(self,name,pid):return accept(self.permitted,str(pid),self.seen,self.frame,name)
    def test_multiple_layers(self):
        self.assertEqual(self.record('exec /x/a 12 17431 3 live',1),'primary')
        self.assertEqual(self.record('exec /x/b 70 17431 3 live',2),'rim')
        self.frame.clear()
        self.assertEqual(self.record('exec /x/a 12 17431 3 live',1),'primary')
    def test_unknown(self):
        for s in ['/x/c 70 17431 3 live','/x/b 70 0 3 live','/x/a 36 17431 3 live','/x/a 12 17431 2 live']:
            with self.assertRaises(RuntimeError):self.record('exec '+s,8)
    def test_duplicates(self):
        self.record('exec /x/b 70 17431 3 live',1)
        with self.assertRaises(RuntimeError):self.record('exec /x/b 12 17431 3 live',2)
    def test_process_replaced(self):
        self.record('exec /x/b 70 17431 3 live',1)
        self.frame.clear()
        with self.assertRaises(RuntimeError):self.record('exec /x/b 70 17431 3 live',3)
    def test_resolve(self):
        w=Path('.integrate/rr17').resolve()
        self.assertTrue((w/'ram-input').is_mount())
        with tempfile.TemporaryDirectory(dir=w/'ram-input') as tmp:
            folders={}
            for i,layer in enumerate(['first','second']):
                p=Path(tmp)/f'layer{i}'
                p.mkdir()
                folders[layer]=str(p)
            cfg=dict(layer_sources=folders,live=True,count=3,seed=17431,spp=12)
            params=['/Applications/Blender.app/Contents/MacOS/Blender','-P',str(w/'src/bench/huge/composite.py'),'--',json.dumps(cfg)]
            with patch.dict(os.environ,R17_LAYER_LIMITS=json.dumps({'first':[12],'second':[12,70]})):
                self.assertEqual(len(register(params,str(w/'bin/aux/instanced'))),3)
                with self.assertRaises(AssertionError):register(params,str(w/'bin/base/instanced'))
if __name__=='__main__':unittest.main()
