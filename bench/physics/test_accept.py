"""Fast tests for evidence integrity, without a GPU or Blender."""
import json, unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from accept import dark_mode, tile_error, clipped, check_run, isolated, work
from adapter import specialize
from profiles import plan, cases, validate_transport, FLAGS

class Audit(unittest.TestCase):
    def test_pilot_backend_is_locked(self):
        record = {'dark_denoiser':'oidn-quality'}
        self.assertEqual(dark_mode({}, 'pilot-beauty'), 'oidn-quality-metal')
        self.assertEqual(dark_mode(record, 'pilot-beauty'), 'oidn-quality')
        self.assertEqual(dark_mode(record, 'pilot-raw'), 'none')
        with self.assertRaises(ValueError):
            dark_mode({'dark_denoiser':'none'}, 'pilot-beauty')

    def test_paired_profiles(self):
        p, q, c = [plan(k) for k in ('physics','product','control')]
        self.assertEqual(p['cases'], q['cases'])
        self.assertEqual(c['cases'], q['cases'])
        self.assertEqual(len(c['cases']), 18)
        self.assertEqual(c['cycles'], q['cycles'])
        self.assertEqual(FLAGS['product'], '')
        self.assertEqual(FLAGS['control'], 'PHYSICS_UNCLAMPED=1')
        forced = plan('clamped')['cycles']
        self.assertEqual({k for k in forced if forced[k] != q['cycles'][k]},
                         {'sample_clamp_indirect'})
        self.assertEqual(p['cycles']['sample_clamp_indirect'], 0)
        self.assertEqual(p['cycles']['blur_glossy'], 0)
        self.assertEqual(p['cycles']['glossy_bounces'],12)
        self.assertEqual(forced['sample_clamp_indirect'], 10)
        self.assertEqual(q['cycles']['sample_clamp_indirect'], 0)
        self.assertEqual(q['cycles']['blur_glossy'], 0)
        self.assertEqual(q['cycles']['glossy_bounces'], 8)
        self.assertEqual(plan('legacy')['cycles']['glossy_bounces'], 4)

    def test_product_refuses_wrong_preset(self):
        validate_transport('native', ['physics'])
        validate_transport('native-r6', ['physics', 'product'])
        with self.assertRaisesRegex(ValueError, 'R6'):
            validate_transport('native', ['product'])
        self.assertEqual(specialize(Path('crates/neoblender-render/src')), 'native-r6')

    def test_convergence_and_resolution_controls(self):
        from convergence import high
        from boundary import frames
        for profile in ['physics','product','control']:
            source=plan(profile)
            swept=high(profile,16384)
            self.assertEqual(swept['cycles'],source['cycles'])
            self.assertEqual(len(swept['cases']),4)
            for key,case in swept['cases'].items():
                self.assertEqual(dict(source['cases'][key],spp=16384),case)
        raw=frames(False)
        self.assertEqual(len(raw),18)
        self.assertEqual({k:dict(v,denoise=True) for k,v in raw.items()},frames(True))

    def test_signed_integral(self):
        a=np.array([0.,1.,10.])
        b=np.array([0.,1.,100.])
        self.assertAlmostEqual(clipped(a,b), 100*90/101)
        self.assertLess(clipped(b,a),0)
        self.assertIsNone(clipped(a,a*0))

    def test_isolation(self):
        a=np.ones((9,9,3))
        a[4,4]=100
        self.assertEqual(isolated(a),1)
        a[4,5]=100
        self.assertEqual(isolated(a),0)

    def test_tiles_detect_canceling_errors(self):
        a=np.ones((192,192,3))
        b=a.copy()
        b[48:96,96:144,1] += .125
        b[:48,144:,1] -= .125
        self.assertEqual(0,clipped(b,a))
        tile=tile_error(b,a)
        self.assertEqual(12.5,tile['worst_tile_pct'])
        self.assertEqual('G',tile['channel'])

    def test_unrecognized_loader(self):
        with TemporaryDirectory(dir=work) as tmp:
            p=Path(tmp)
            for f in ('metal_pt.rs','metal_pt.metal','pathtracer.rs'): (p/f).write_text('')
            with self.assertRaises(ValueError): specialize(p)

    def test_evidence_refuses_silent_fallback(self):
        with TemporaryDirectory(dir=work) as tmp:
            p=Path(tmp)
            d=cases()
            (p/'inputs.json').write_text(json.dumps({'cases':d}))
            logs = [dict(brdf='m')]*24+[dict(name=k, spp=c['spp'], seed=c['seed'],
                                           device='cpu', denoiser='none') for k,c in d.items()]
            (p/'data.jsonl').write_text('\n'.join(map(json.dumps, logs)))
            with self.assertRaisesRegex(ValueError,'Unexpected settings'): check_run(p)
            (p/'data.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError,'Incomplete run'): check_run(p)

if __name__=='__main__':
    unittest.main()
