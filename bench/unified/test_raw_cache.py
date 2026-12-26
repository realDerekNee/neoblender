"""No Blender, real queue, GPU or project data. Simulate the v1 reference receipts."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import engine
import leases
import plan
import raw_cache


def sha(image):
    return hashlib.sha256(image.astype("<f4").tobytes()).hexdigest()


class RawCache(unittest.TestCase):
    studio = dict(version=plan.VERSION,blender="binary",oidn="oidn")

    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)
        self.cache=self.base/"v1"
        self.out=self.base/"new-run"

    def fixture(self, instance, adapter=False):
        job=next(j for j in plan.sequence()["development"]
                 if (j["backend"]=="instance" if instance else j["frames"]>1))
        out=self.out/job["id"]/"000"
        out.mkdir(parents=True)
        ctx=engine.Frame(job,0,out,self.base,None,None,self.base)
        with patch.object(raw_cache,"data",side_effect=lambda path:
                          {"sha256":{}} if path.name=="KIT.json" else plan.data(path)):
            key=list(raw_cache.fingerprints(ctx,self.studio))[int(adapter)]
        path=self.cache/job["id"]/("5.3.0-"+plan.VERSION)/"000"/plan.checksum(key)
        path.mkdir(parents=True)
        hashes=[]
        labels=[]
        films=[]
        for i,entry in enumerate(key["ranges"]):
            name=ctx.label+f"-ref{i:02}"
            labels.append(name)
            folder=path/"tickets"/name
            folder.mkdir(parents=True)
            pixels=np.full((4,5,3),.125*(1+i),np.float32)
            films.append(pixels)
            hashes.append(sha(pixels))
            t=dict(devices=["GPU"],backend="GPU",rt="ON",res=[5,4])
            base=dict(ms=[7],rgb_sha256=hashes[-1])
            if instance:
                t.update(use_sample_subset=False,use_denoising=False,use_adaptive_sampling=False,
                         camera="Cam",frame=1,view="AgX",look="None",gamma=1,exposure=0)
                identity=dict(version=plan.VERSION,transport=t,configured=["CPU"],project_device=["CPU"])
                row=dict(identity,persistent=True,blender="5.3.0",rows=[dict(base,seed=entry[0],spp=256)])
            else:
                t.update(view={},saved=ctx.cfg["saved"],persistent=True)
                identity=t
                row=dict(base,sample_range=entry,transport=t,denoised=False,adaptive=False,threshold=None)
            plan.write(folder/"cycles.json",row)
            (folder/"cycles.log").write_text("raw-only")
            cmd=dict(start=2,end=3,rc=0,log="cycles.log",flags=plan.FRESH)
            plan.write(folder/"lease.json",dict(ticket=name,take=1,end=4,held=3,valid=True,device=False,
                       events=[],competitors=[],commands=[cmd],files={p.name:plan.digest(p) for p in folder.iterdir()}))
        mean=np.mean(films,axis=0,dtype=np.float64)
        np.save(path/"mean.npy",mean,allow_pickle=False)
        Image.new("RGB",(5,4)).save(path/"reference.png")
        plan.write(path/"reference.json",dict(inputs=sorted(hashes),sha256=sha(mean),transport=identity,
                   display=plan.digest(path/"reference.png"),samples=key["ranges"],tickets=labels+[ctx.label+"-view"]))
        plan.write(path/"manifest.json",dict(keys=key,origin=dict(revision=raw_cache.ORIGIN),
                   files={str(p.relative_to(path)):plan.digest(p) for p in path.rglob("*") if p.is_file()}))
        return ctx,path,key

    def test_cached_project_never_imports_a_display_or_clock(self):
        ctx,path,_=self.fixture(True,True)
        self.assertIsNone(raw_cache.restore(ctx,self.studio,self.cache,require_separate=True))
        parts,hashes,acc=raw_cache.restore(ctx,self.studio,self.cache)
        self.assertEqual(parts,plan.samples(ctx.job))
        self.assertEqual(len(hashes),2)
        self.assertTrue(np.all(acc/512==.1875))
        self.assertEqual(sorted(p.name for p in (self.out/"tickets").iterdir()),ctx.reference_tickets)
        self.assertEqual([p.name for p in ctx.out.iterdir()],["cache.json"])
        self.assertIsNone(raw_cache.restore(ctx,dict(self.studio,blender="other"),self.cache))
        with (path/"mean.npy").open("ab") as f:
            f.write(b"corrupt")
        with self.assertRaisesRegex(ValueError,"damaged"):
            raw_cache.restore(ctx,self.studio,self.cache)

    def test_single_raw_film_requires_an_independent_second_sample(self):
        ctx,path,key=self.fixture(False)
        parts,hashes,acc=raw_cache.read_entry(ctx,key,path)
        self.assertEqual(parts,[(587,256,0,256)])
        self.assertEqual(len(hashes),1)
        self.assertTrue(np.all(acc==32))
        with self.assertRaises(ValueError):
            plan.complete(parts,ctx.job)
        self.assertFalse((ctx.out/"reference.png").exists())

    def test_mixed_film_recomputes_mean_and_display_before_pairing(self):
        ctx,path,key=self.fixture(False)
        ctx.queue=leases.Queue(self.out)
        ctx.queue.lock=self.base/".gpu-bench.lock"
        (self.base/".gpu-queue").mkdir()
        calls=[]
        def bg(t,tag,script,opts,hook=None):
            calls.append(tag)
            t.meta["commands"].append(dict(rc=0,start=t.meta["take"],end=t.meta["take"],
                                          log=tag+".log",flags=plan.FRESH))
            if tag=="cycles":
                self.assertEqual(opts["range"],(9941,256,0,256))
                self.assertTrue(opts["reference"])
                np.full(ctx.shape,.375,dtype="<f4").tofile(opts["dest"])
                return dict(transport=ctx.identity,denoised=False,adaptive=False,threshold=None,
                            sampling=dict(protocol=raw_cache.cycles_policy.RAW_POLICY,
                            use_denoising=False,use_adaptive_sampling=False,use_sample_subset=False,
                            reference=True,adaptive_threshold=None,layers=[]),
                            sample_range=list(opts["range"]),rgb_sha256=plan.digest(opts["dest"]),ms=[2])
            src,_,dest=opts["images"][0]
            self.assertTrue(np.all(np.fromfile(src,dtype="<f4")==.25))
            for src,_,dest in opts["images"]:
                Image.new("RGB",(ctx.w,ctx.h),color="white").save(dest)
            return dict(view=ctx.view,count=3)
        ctx.bg=bg
        with patch.object(raw_cache,"restore",side_effect=lambda c,s,**kw:raw_cache.read_entry(c,key,path)),\
             patch.object(leases,"competitors",return_value=[]),patch.object(leases,"device_messages",return_value=[]):
            ctx.reference([["test",0,0,5,4]],self.studio)
        self.assertEqual(calls,["cycles","display"])
        self.assertTrue(np.all(ctx.ref==.25))
        self.assertEqual(len(ctx.reference_tickets),3)
        self.assertNotEqual(plan.digest(ctx.out/"reference.png"),plan.digest(path/"reference.png"))

    def test_wrong_seed_processed_or_repeated_frames_are_rejected(self):
        ctx,path,key=self.fixture(False)
        row=plan.data(path/"tickets"/(ctx.label+"-ref00")/"cycles.json")
        for fields in (dict(sample_range=[9941,256,0,256]),dict(denoised=True),dict(adaptive=True),
                       dict(ms=[1,2,3]),dict(sampling={"reference":False})):
            with self.assertRaises(ValueError):
                raw_cache.raw_receipt(dict(row,**fields),key["ranges"][0],row["transport"],False,True)

    def test_no_cache_probe_for_sealed_inputs(self):
        ctx=SimpleNamespace(job={"size_bytes":1})
        self.assertIsNone(raw_cache.restore(ctx,self.studio,self.cache))
        self.assertEqual(list(raw_cache.fingerprints(ctx,self.studio)),[])

    def test_skip_low_space_before_queue_or_on_take(self):
        q=leases.Queue(self.base,minimum=15)
        with patch.object(leases.shutil,"disk_usage",return_value=SimpleNamespace(free=14)),\
             patch.object(leases,"lease") as lock:
            with self.assertRaisesRegex(ValueError,"insufficient"):
                with q.take("skip"):
                    self.fail("ran a low-space job")
            lock.assert_not_called()
        with patch.object(leases.shutil,"disk_usage",side_effect=[SimpleNamespace(free=n) for n in (20,14)]),\
             patch.object(leases,"lease") as lock:
            with self.assertRaisesRegex(ValueError,"insufficient"):
                with q.take("skip-after-wait"):
                    self.fail("ran a low-space job")
            lock.assert_called_once()
