import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from blind import BUDGETS, FAMILIES, draw, freeze, generate, verify
from blind_score import failures, frame_metrics, throughput
from holdout import batch, collect, config


class BlindTests(unittest.TestCase):
    def test_one_draw_and_replay(self):
        with tempfile.TemporaryDirectory(dir='.audit') as tmp:
            d = Path(tmp)/'test'
            commit = freeze(d,['HEAD'],'smoke','product')
            with self.assertRaises(ValueError):
                draw(d,'uncommitted')
            receipt = draw(d,commit)
            with self.assertRaises(FileExistsError):
                draw(d,commit)
            p,pack = verify(d,receipt)
            self.assertEqual(len(pack['frames']),10)
            self.assertTrue(set(pack['seeds']).isdisjoint(pack['reference_seeds']))
            self.assertNotEqual(pack,generate(p,'other'))
            for k in ('f08','f09'):
                a,b = (pack['frames'][i] for i in ('f07',k))
                self.assertEqual(a['lights'],b['lights'])
                self.assertEqual(1,sum(o!=b['objects'][i] for i,o in a['objects'].items()))
            views = list(pack['frames'])
            self.assertEqual(batch(pack,p,'target',views),batch(pack,p,'off',views))
            p['limits']['tile'] = 2
            (d/'freeze.json').write_text(json.dumps(p))
            with self.assertRaises(ValueError):
                verify(d,receipt)

    def test_collect_locked_evidence(self):
        # Serialized fixture, no calls to Blender and no synthetic speed report.
        p = dict(tier='full', budget=BUDGETS['full'], profile='product',
                 candidates={'candidate':'abc'})
        pack = dict(frames={'f00':dict(w=4,h=4)}, seeds=[1,2,3], reference_seeds=[4,5])
        records = {'candidate':dict(binary='probe',revision='abc')}
        identity = ('test',('gpu',))
        def put(path, obj):
            path.write_text(json.dumps(obj))
        def film(path, name, value=1.):
            np.full((4,4,3),value,dtype='<f4').tofile(path/(name+'.f32'))
        with tempfile.TemporaryDirectory(dir='.audit') as tmp:
            d = Path(tmp)
            folder = d/'renders/f00'
            for group in ('reference','target','off'):
                cases = batch(pack,p,group,['f00'])
                job = config(p,group,cases)
                c = folder/group if group=='reference' else folder/group/'cycles'
                c.mkdir(parents=True)
                put(c/'plan.json',job)
                actual = {}
                for name,v in cases.items():
                    film(c,name)
                    settings = dict(job['cycles'],seed=v['seed'],samples=v['spp'])
                    actual[name] = dict(blender='test',devices=['gpu'],settings=settings,mean=1.)
                put(c/'actual.json',actual)
                if group=='reference':
                    continue
                neo = folder/group/'probe'
                neo.mkdir()
                (neo/'revision.txt').write_text('abc')
                put(neo/'inputs.json',dict(cases=cases))
                flags = dict(NB_RENDER_CORE='1',NB_WAVEFRONT='1')
                if group=='off':
                    flags['NB_PHYSICS_UNCLAMPED']='1'
                put(neo/'settings.json',flags)
                with (neo/'data.jsonl').open('w') as f:
                    for name,v in cases.items():
                        film(neo,name)
                        row = dict(name=name,spp=v['spp'],seed=v['seed'],device='metal',denoiser='none')
                        print(json.dumps(row),file=f)
            def read(platform):
                return collect(d,p,pack,records,'f00',platform)
            images,_,verified = read(None)
            self.assertEqual(verified,identity)
            self.assertEqual(len(images),14)
            with self.assertRaisesRegex(ValueError,'version or device changed'):
                read(('different version',('gpu',)))
            with self.assertRaisesRegex(ValueError,'version or device changed'):
                read(('test',('cpu',)))
            film(c,'f00_1',.5)
            with self.assertRaisesRegex(ValueError,'captured mean'):
                read(identity)
            film(c,'f00_1')
            (neo/'revision.txt').write_text('changed')
            with self.assertRaisesRegex(ValueError,'SHA'):
                read(identity)

    def test_no_cherry_picking(self):
        p = dict(tier='full',budget=BUDGETS['full'],families=FAMILIES)
        rows = [dict(frame=i,trial=j,neo=dict(seconds=[1,1,2],failed=[]),
                     cycles=dict(seconds=[2,2,1],failed=[])) for i in range(10) for j in range(3)]
        self.assertEqual(throughput(rows,p)['speedup'],2)
        with self.assertRaises(ValueError):
            throughput(rows[:-1],p)
        with self.assertRaises(ValueError):
            throughput(rows[:-1]+[rows[0]],p)
        rows[-1]['neo']['failed'].append('tile')
        self.assertIsNone(throughput(rows,p)['speedup'])
        rows[-1]['neo']['seconds'].pop()
        with self.assertRaises(ValueError):
            throughput(rows,p)

    def test_local_energy_outlier_clip_and_motion(self):
        ref = np.ones((36,64,3))
        control = frame_metrics(ref,ref,ref,ref)
        x = ref.copy()
        x[:9,:16] = 1.4
        x[-9:,-16:] = .6
        r = frame_metrics(x,x*2,ref,ref,(2*ref,ref))
        self.assertAlmostEqual(r['energy'],0)
        self.assertTrue({'tile','clip_gap','temporal','excess'}<=set(failures(r,control)))
        x[14,22] = 35
        self.assertIn('isolated',failures(frame_metrics(x,x,ref,ref),control))
        x[14,22] = np.nan
        with self.assertRaises(ValueError):
            frame_metrics(x,x,ref,ref)

    def test_reference_noise_disqualifies_both(self):
        ref = np.ones((4,4,3))
        r = frame_metrics(ref,ref,.85*ref,1.15*ref)
        self.assertIn('reference_noise',failures(r,r))
