"""Offline tests. Artificial receipts live in a temporary directory and never access a holdout."""
import unittest,sys,json,os,time,tempfile
from pathlib import Path
from unittest.mock import patch
import delivery13 as d
import delivery_report13 as r
from delivery_review13 import approved
import lane13 as l

class Delivery(unittest.TestCase):
    def setUp(self):
        self.dir=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.temp=Path(self.dir.name)
        self.addCleanup(self.dir.cleanup)
        for obj,k,v in [(d,'DEST',self.temp),(r,'d',self.temp),(r.p,'out',self.temp)]:
            ctx=patch.object(obj,k,v);ctx.start();self.addCleanup(ctx.stop)

    def test_refuse_implicit_or_cpu_filter(self):
        good=dict(device='metal',denoise=True,denoise_ms=14,denoiser='oidn-quality-metal')
        flags=dict(NB_OIDN_DEVICE='metal')
        l.require_metal_filter(flags,good)
        for edits in [dict(device='cpu'),dict(denoiser='oidn-quality'),dict(denoise=False),
                      dict(denoiser='oidn-full-joint-metal'),dict(denoise_ms=0)]:
            with self.assertRaises(RuntimeError):l.require_metal_filter(flags,dict(good,**edits))
        with self.assertRaises(RuntimeError):l.require_metal_filter({},good)

    def test_temporal_adjacency(self):
        import film_metrics14 as f
        import numpy as np
        r=np.zeros((16,16,3),np.uint8)
        a,p=f.sample(r+120,r)
        b,q=f.sample(r+155,r+20,p)
        self.assertIsNone(a['adjacent_mse'])
        self.assertEqual(b['change_mae'],135)
        self.assertEqual(f.pack([a,b])['adjacent_rms'],15)
        c,_=f.sample(r,r+255,(np.full_like(r,255,dtype=np.int16),r.astype('int16')))
        self.assertEqual(c['adjacent_mse'],510**2)
        self.assertEqual(c['center_mae'],255)
        self.assertEqual(c['change_mae'],255)
        self.assertIsNone(f.pack([a,a])['adjacent_rms'])

    def test_routes_based_on_inputs_only(self):
        from project_mode14 import choose
        inputs=dict(world_input=False,light_inputs=[],compositor=False)
        self.assertEqual(choose(inputs),'instanced')
        self.assertEqual(choose(dict(inputs,compositor=True)),'instanced')
        self.assertEqual(choose(dict(inputs,world_input=True)),'production')
        self.assertEqual(choose(dict(inputs,light_inputs=['LIGHT_FALLOFF'])),'production')
        with self.assertRaises(ValueError):choose(dict(inputs,world_input=True,compositor=True))

    def test_blind_and_pilot_caps(self):
        from delivery_large13 import primary_cap, extra_caps
        for backend in ('production','instanced'):
            self.assertEqual(primary_cap(backend,False),32)
            self.assertEqual(primary_cap(backend,True),12 if backend=='instanced' else 32)
            for final in (True,False):
                self.assertEqual(extra_caps(final,True,backend),())
                self.assertEqual(extra_caps(final,False,backend),(12,) if final and backend=='production' else ())
        with self.assertRaises(ValueError):primary_cap('unknown',True)

    def test_no_retired_glass_or_caustics(self):
        from risk14 import glass_guard,water_guard,WATER_SEEDS
        for cap in (160,192):
            with self.assertRaises(ValueError):glass_guard('perfume_glass',cap)
        for cap in (240,320,512):glass_guard('perfume_glass',cap)
        flags=dict(NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_WAVEFRONT=1,NB_CORE_DIFFUSE=0,NB_ADAPTIVE=.005,
                   NB_OIDN_PREFILTER='accurate',NB_OIDN_DEVICE='metal',DENOISE=1)
        for seed in WATER_SEEDS:water_guard(dict(flags,SEED=seed),256,seed)
        for cap,seed,extra in ((3072,42,{}),(256,42,{}),(3072,171,{}),(256,171,{'NB_CAUSTICS_TRANSPORT':'cascade'}),(256,353,{'NB_RENDER_CORE':1})):
            with self.assertRaises(ValueError):water_guard(dict(flags,SEED=seed,**extra),cap,seed)

    def test_no_hang_replays(self):
        from risk14 import project_guard
        flags=dict(NB_BENCH_STOP_ON_RESET='1',NB_RENDER_CORE=0,NB_CORE_TRACE=0)
        args=['target/r15bench/instanced','scratch',12,17431,3,'trial']
        project_guard('target/r15bench',args,flags)
        for q in [args[:2]+[32,17431,3,'trial'],args[:2]+[8,26713,3,'A'],['other/instanced']+args[1:]]:
            with self.assertRaises(ValueError):project_guard('target/r15bench',q,flags)
        with self.assertRaises(ValueError):project_guard('target/r15bench',args,dict(flags,NB_TRIAL_VECTOR_SUPPORT=0))
        for h,cap,seed in [(360,128,42),(360,128,4523),(1080,152,17431),(1080,352,17431)]:
            job=dict(profile='scene',spp=cap,seed=seed,runs=3,height=h)
            with self.assertRaises(ValueError):project_guard('target/r15bench',['target/r15bench/production',json.dumps(job)],flags)
        job=dict(profile='scene',spp=32,seed=17431,runs=3,height=1080)
        project_guard('target/r15bench',['target/r15bench/production',json.dumps(job)],flags)

    def test_animated_seed_isolation(self):
        from types import SimpleNamespace as Obj
        from seed14 import bind_seed,verify
        channels=[Obj(data_path=k,mute=False) for k in ('cycles.seed','cycles.blur_glossy','frame_start')]
        layer=Obj(strips=[Obj(channelbags=[Obj(fcurves=channels)])])
        sc=Obj(name='main',frame_current=1,update_tag=lambda:None,animation_data=Obj(action=Obj(layers=[layer])))
        r=bind_seed(sc)
        self.assertEqual([c.mute for c in channels],[True,False,False])
        self.assertEqual(bind_seed(sc)['muted'],[])
        config=dict(sweep='256:233:1,256:9941:1')
        st=dict(scene='main',frame=1)
        r.update(job=config['sweep'],actual=[[256,233,1],[256,9941,1]])
        verify([r],config,st)
        r['actual'][1][1]=1
        with self.assertRaises(AssertionError):verify([r],config,st)
        with self.assertRaises(AssertionError):verify([],config,st)

    def test_dedicated_interval(self):
        for stamp in (d.START-1,d.STOP,d.STOP+20):
            with patch.object(d.time,'time',lambda:stamp), self.assertRaises(RuntimeError):
                d.checked_now()
        with patch.object(d.time,'time',lambda:d.START), patch.object(d.f,'release') as gate:
            d.checked_now()
            gate.assert_called_once()
        with patch.object(d.time,'time',lambda:d.START), patch.object(d.f,'release',side_effect=RuntimeError('unfrozen')):
            with self.assertRaises(RuntimeError):d.checked_now()
        self.assertEqual(d.STOP-d.START,9180)

    def test_no_access_before_completion(self):
        with patch.object(l,'read',side_effect=AssertionError('premature source read')):
            for key in d.BLIND:
                with self.assertRaises(RuntimeError):d.blind_source(key)

    def test_duplicate_or_expired_ticket(self):
        f=self.temp/'queue.log'
        l.write(dict(owner='123',scene='spring',exclusive=True,head=l.head),self.temp/'lease-spring.json')
        def lines(n):
            return ''.join(f'{d.START+i} {ev} spring {tail}\n' for i,ev,tail in
                           [(0,'REQUEST',''),(1,'TAKE',123),(1+n,'END',123),(2+n,'RETURN',0)])
        f.write_text(lines(569));self.assertTrue(d.exclusive('spring'))
        f.write_text(lines(570))
        with self.assertRaises(AssertionError):d.exclusive('spring')
        f.write_text(lines(5)+lines(5))
        with self.assertRaises(AssertionError):d.exclusive('spring')
        f.write_text(lines(5).replace('RETURN spring 0','RETURN spring 76'))
        self.assertFalse(d.exclusive('spring'))

    def test_manifest_omits_wrong_version(self):
        l.write(dict(d.registry(),head='other'),self.temp/'registry.json')
        self.assertFalse(d.complete_suite())
        with self.assertRaises(AssertionError):d.bind()

    def test_regression_and_public_tables_are_different(self):
        self.assertEqual(len(r.PAIRS),10)
        self.assertTrue(set(d.BLIND)<set(r.PAIRS))
        self.assertEqual(set(d.FIRST)-set(r.PAIRS),{'film','volume','water','speaker_light'})
        self.assertEqual(len(r.DESC),10)
        self.assertTrue(set(d.BLIND).isdisjoint(d.FIRST))

    def test_perfume_missing_review(self):
        with patch('delivery_review13.folder',self.temp):
            cy={'tag':'cycles'}
            self.assertEqual(approved([cy,{'tag':'auto0.01'}]),[cy])

    @patch.object(d,'verify')
    @patch.object(d,'bind')
    @patch.object(d,'receipts',return_value={})
    @patch.object(r,'physical',return_value=True)
    def test_no_false_delivery(self,*unused):
        r.render()
        out=l.read(self.temp/'results.json')
        self.assertEqual(out['status'],'incomplete')
        self.assertIsNone(l.read(self.temp/'internal.json'))
        self.assertFalse(out['holdout_win'])
        self.assertEqual(len(out['suite']['scenes']),10)
        for item in out['suite']['scenes']:
            self.assertIsNone(item['x'])
            self.assertEqual(item['build'],l.head)
            self.assertTrue(item['source'].endswith(tuple(str(i) for i in range(2,16))))
            for field in ['en','zh','detail_en','detail_zh','id']:self.assertTrue(item[field])

if __name__=='__main__':unittest.main()
