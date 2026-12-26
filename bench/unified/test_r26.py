"""R26 offline fixtures: no camera, project, device, or real queue is opened."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import engine
import leases
import plan
import quality
import raw_cache
import raw_pair
import reference_cache as cache
import references
import run
import cycles_policy
import raw_passes


class Progressive(unittest.TestCase):
    machine=dict(machine="one",chip="M5 Max",os="system",version=plan.VERSION,
                 blender="blender-digest",oidn="oidn-digest")
    boxes=[["area",0,0,8,8]]

    def setUp(self):
        scratch=tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root=Path(scratch.name)
        self.cache=self.root/"cache"
        self.cache.mkdir()
        self.jobs={j["id"]:j for j in plan.sequence()["development"]}
        self.calls=[]
        self.fail_at=None
        self.queue=leases.Queue(self.cache)
        self.queue.lock=self.root/".gpu-bench.lock"
        (self.root/".gpu-queue").mkdir()
        for item in [patch("leases.competitors",return_value=[]),
                     patch("leases.device_messages",return_value=[]),
                     patch("raw_cache.restore",return_value=None)]:
            item.start()
            self.addCleanup(item.stop)

    def frame(self,job="film",index=0):
        folder=Path(tempfile.mkdtemp(dir=self.root))
        ctx=engine.Frame(self.jobs[job],index,folder,folder,self.queue,Path("no-blender"),self.root)
        ctx.bg=lambda t,tag,script,opts,hook=None:self.worker(t,tag,script,dict(ctx.cfg,**opts),hook)
        return ctx

    def worker(self,t,tag,script,opts,hook=None):
        t.meta["commands"].append(dict(rc=0,start=t.meta["take"],end=t.meta["take"],
                                      log=tag+".log",flags=plan.FRESH))
        (t.path/(tag+".log")).write_text("fixture")
        if tag=="cycles":
            self.assertTrue(opts["reference"])
            inst="sweep" in opts
            if inst:
                n,seed,runs=map(int,opts["sweep"].split(":"))
                self.assertEqual(runs,1)
                dest=Path(opts["dest"])/f"{n}-{seed}.rgb"
            else:
                seed,n,offset,count=opts["range"]
                self.assertEqual((opts["runs"],offset,count),(1,0,n))
                dest=Path(opts["dest"])
            self.calls.append(seed)
            if self.fail_at==len(self.calls):
                raise RuntimeError("injected interruption")
            i,root=divmod(seed,cycles_policy.STRIDE)
            # First pair differs by 4 RGB8 steps. After two blocks their
            # average differs by 1 step. Neither arm reuses the other.
            left=root!=9941
            value=([100,104] if i==0 else [102,100.1])[not left]
            np.full((8,8,3),value/255,dtype="<f4").tofile(dest)
            sample=dict(protocol=cycles_policy.RAW_POLICY,use_adaptive_sampling=False,
                        use_denoising=False,use_sample_subset=False,reference=True,
                        layers=[],adaptive_threshold=None)
            tport=dict(res=[8,8],backend="GPU",devices=["test"],rt="ON",persistent=True)
            receipt=dict(ms=[12.],rgb_sha256=plan.digest(dest))
            if inst:
                tport.update(use_adaptive_sampling=False,use_denoising=False,use_sample_subset=False,
                             frame=4,camera="cam",view="AgX",exposure=-2,look="None",gamma=1,
                             raw_consumers=[["Layers","Layer","Mix","B_Color"]],scene_film_exposure=1.)
                row=dict(transport=tport,version=plan.VERSION,blender="5.3.0",configured=["CPU"],
                         project_device=["CPU"],sampling=sample,persistent=True,rows=[dict(receipt,seed=seed,spp=n)])
            else:
                row=dict(receipt,sample_range=list(opts["range"]),sampling=sample,adaptive=False,
                         threshold=None,denoised=False,transport=dict(tport,view={},saved=opts["saved"]))
        else:
            for src,_,dest in opts["images"]:
                image=np.fromfile(src,dtype="<f4").reshape(8,8,3)
                Image.fromarray(np.rint(image*255).astype(np.uint8)).save(dest)
            row=dict(view=opts["view"],count=3)
        plan.write(t.path/(tag+".json"),row)
        return row

    def build(self,job="film",index=0,limit=None):
        ctx=self.frame(job,index)
        store=cache.Entry(self.cache,ctx,self.machine)
        doc=cache.prepare(ctx,store,self.machine,"fixture",self.boxes,limit)
        return store,ctx,doc

    def test_strict_40_db_boundary(self):
        a=np.zeros((20,20,3),dtype=np.uint8)
        other=a.copy()
        # 867*9 = 7803 = (20*20*3)*255^2/10000.
        other.flat[:867]=3
        value=raw_pair.display_psnr(a,other)
        self.assertEqual(value["db"],40.0)
        self.assertFalse(value["above_floor"])
        other.flat[0]=2
        self.assertTrue(raw_pair.display_psnr(a,other)["above_floor"])
        other.flat[0]=4
        self.assertFalse(raw_pair.display_psnr(a,other)["above_floor"])

    def test_resume_progress_and_cache_only_hit(self):
        with self.assertRaises(raw_pair.ReferencePending):
            self.build(limit=1)
        self.assertEqual(self.calls,[587,9941])
        store,ctx,doc=self.build()
        self.assertEqual(self.calls,[587,9941,587+cycles_policy.STRIDE,9941+cycles_policy.STRIDE])
        self.assertEqual([h["full"]["above_floor"] for h in doc["history"]],[False,True])
        self.assertEqual(len(doc["tickets"]),5)
        self.assertTrue(np.allclose(ctx.ref,101.525/255))
        self.assertFalse(store.checkpoint.exists())
        self.assertFalse(list(store.path.glob("arm*.npy")))
        _,fresh,_=self.build()
        self.assertEqual(len(self.calls),4)
        self.assertTrue(np.array_equal(fresh.ref,ctx.ref) and np.array_equal(fresh.sigma,ctx.sigma))
        base=self.root/"scored"
        (base/"tickets").mkdir(parents=True)
        out=base/"film"/"000"
        out.mkdir(parents=True)
        ctx=self.frame()
        ctx.out=out
        ctx.reference(self.boxes,self.machine,self.cache)
        self.assertEqual(quality.reference_evidence(ctx.job,0,base)[0]["sha256"],fresh.refhash)
        self.assertEqual(leases.budget(base,"film")["leases"],0)
        self.assertEqual(len(self.calls),4)

    def test_interruption_after_one_commit(self):
        self.fail_at=2
        with self.assertRaisesRegex(RuntimeError,"injected"):
            self.build()
        store,_,_=self.build()
        self.assertEqual(self.calls.count(587),1)
        self.assertEqual(self.calls.count(9941),2)
        self.assertTrue(list(store.path.glob("interrupted-*")))
        self.assertFalse(self.queue.lock.exists())

    def test_never_import_changed_checkpoint(self):
        with self.assertRaises(raw_pair.ReferencePending):
            self.build(limit=1)
        next(self.cache.rglob("arm0-*.npy")).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            self.build()
        self.assertEqual(len(self.calls),2)

    def test_tampered_linear_cache_is_rejected(self):
        store,_,_=self.build()
        (store.path/"pair.npz").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError,"changed R26"):
            self.build()
        self.assertEqual(len(self.calls),4)

    def test_frame_build_profile_and_holdout_separation(self):
        a=self.frame()
        base=cache.Entry(self.cache,a,self.machine)
        for other in [cache.Entry(self.cache,self.frame(index=1),self.machine),
                      cache.Entry(self.cache,a,dict(self.machine,blender="different"))]:
            self.assertNotEqual(base.path,other.path)
        a.cfg["saved"]=dict(a.cfg["saved"],exposure=2)
        self.assertNotEqual(base.key,cache.Entry(self.cache,a,self.machine).key)
        with self.assertRaises(ValueError):
            references.selected(plan.sequence(),["gaku"])
        with self.assertRaises(ValueError):
            cache.Entry(self.cache,NS(job={"size_bytes":1}),self.machine)

    def test_instance_extra_block_and_receipts(self):
        store,ctx,doc=self.build("lone-monk")
        self.assertEqual(len(self.calls),4)
        self.assertEqual(doc["history"][-1]["per_arm"],512)
        self.assertEqual(doc["transport"]["transport"]["raw_consumers"][0][-1],"B_Color")
        self.assertEqual(len(list(store.tickets.glob("*-ref*/cycles.json"))),4)
        with self.assertRaisesRegex(ValueError,"changed ticket evidence"):
            (store.tickets/f"{ctx.label}-ref00/cycles.json").write_text("{}")
            self.build("lone-monk")

    def test_no_replayed_seeds_or_unbalanced_extensions(self):
        for job in self.jobs.values():
            parts=plan.progression(job,3)
            self.assertEqual(plan.complete(parts,job),3)
            self.assertEqual(len(set(e[0] for e in parts)),6)
            self.assertTrue(all(p[3]<=1024 for p in parts))
            for invalid in (parts[:-1],parts[:-1]+parts[:1],parts[:-2]+parts[-2:][::-1]):
                with self.assertRaises(ValueError):
                    plan.complete(invalid,job)

    def test_reference_launcher_does_not_time_frames_or_open_holdouts(self):
        job=self.jobs["lone-monk"]
        opts=run.arguments(["references","--reference-cache",str(self.cache),"--only",job["id"]])
        opts.assets=self.root
        opts.blender=Path("fake")
        opts.output=self.root
        jobs={"development":[job],"holdout":plan.sequence()["holdout"]}
        with patch.object(references,"Queue",return_value=self.queue), \
             patch.object(engine.Frame,"bg",self.worker),patch.object(engine.Frame,"pair",side_effect=AssertionError), \
             patch("raw_pair.regions",return_value=self.boxes),patch("reference_cache.regions",return_value=self.boxes), \
             patch("shutil.disk_usage",return_value=NS(free=42*run.GIB)):
            with self.assertRaisesRegex(ValueError,"run references first"):
                references.require_entries(opts,jobs,self.machine)
            references.generate(opts,jobs,"revision-A",self.machine)
            references.require_entries(opts,jobs,self.machine)
            with patch.object(cycles_policy,"POLICY","new-timed-policy"):
                references.generate(opts,jobs,"revision-B",self.machine)
            self.assertEqual(len(self.calls),4)
            self.assertEqual(sorted(plan.data(f)["frames"][0]["hit"] for f in self.cache.glob("generation-*.json")),
                             [False,True])
            self.assertFalse((self.cache/"gaku").exists())


    def test_stills_published_before_film_and_independent_resume(self):
        # Use one representative still and the complete film schedule. The
        # handoff must exist before a single film block can acquire the queue.
        plan_a={"development":[self.jobs["film"],self.jobs["lone-monk"]],"holdout":[]}
        calls=[]
        def simulated(ctx,entry,machine,revision,boxes,limit):
            if ctx.job["frames"]>1:
                handoff,=self.cache.glob("stills-ready-*.json")
                self.assertEqual(list(plan.data(handoff)["stills"]),["lone-monk-000"])
            calls.append(ctx.label)
            ctx.boxes=self.boxes
            entry.path.mkdir(exist_ok=True,parents=True)
            plan.write(entry.manifest,dict(keys=entry.keys))
            return dict(history=[dict(per_arm=256)],psnr=dict(full=dict(db=42)))
        def opts(*argv):
            options=run.arguments(["references","--reference-cache",str(self.cache),*argv])
            options.assets=options.output=self.root
            return options
        whole=opts()
        just_stills=opts("--stills-only")
        movie=opts("--only","film")
        with patch.object(references,"Queue",return_value=self.queue), \
             patch.object(references,"prepare",side_effect=simulated), \
             patch("shutil.disk_usage",return_value=NS(free=42*run.GIB)):
            with self.assertRaisesRegex(ValueError,"still reference missing"):
                references.generate(movie,plan_a,"fixture",self.machine)
            self.assertEqual(calls,[])
            references.generate(just_stills,plan_a,"fixture",self.machine)
            self.assertEqual(calls,["lone-monk-000"])
            self.assertEqual(references.require_entries(whole,plan_a,self.machine),[self.jobs["lone-monk"]])
            references.generate(movie,plan_a,"fixture",self.machine)
            self.assertEqual(calls[1:],[f"film-{i:03}" for i in range(0,181,10)])
            self.assertEqual(references.require_entries(whole,plan_a,self.machine),list(reversed(plan_a["development"])))
            self.assertEqual(references.require_entries(just_stills,plan_a,self.machine),[self.jobs["lone-monk"]])
            self.assertFalse((self.cache/"film"/("5.3.0-"+plan.VERSION)/"001").exists())

    def test_incomplete_still_blocks_film(self):
        options=run.arguments(["references","--reference-cache",str(self.cache)])
        options.assets=options.output=self.root
        cases={"development":[self.jobs["lone-monk"],self.jobs["film"]],"holdout":[]}
        with patch.object(references,"Queue",return_value=self.queue), \
             patch.object(references,"prepare",side_effect=RuntimeError("incomplete")) as prepare, \
             patch("shutil.disk_usage",return_value=NS(free=42*run.GIB)):
            with self.assertRaisesRegex(ValueError,"incomplete references"):
                references.generate(options,cases,"fixture",self.machine)
            self.assertEqual(prepare.call_count,1)
            self.assertFalse(list(self.cache.glob("stills-ready-*.json")))
            self.assertFalse((self.cache/"film").exists())

    def test_suite_continues_same_directory_when_film_ready(self):
        suite=plan.sequence()
        target=self.root/"results"
        target.mkdir()
        options=run.arguments(["suite","--stills-only","--output",str(target),
                               "--reference-cache",str(self.cache)])
        measured=[]
        def job_runner(job,*args):
            measured.append(job["id"])
            plan.write(target/job["id"]/"done.json",{})
        def probes(*args):
            plan.write(target/"physical.json",{})
        with patch.object(run,"timing_preflight",return_value=({},{"devices":["test"]})), \
             patch.object(run,"run_job",side_effect=job_runner),patch.object(run,"publish"), \
             patch.object(run,"machine_info",return_value=self.machine),patch.object(run.audit,"run",side_effect=probes), \
             patch.object(references,"missing_entries",return_value=[]),patch.dict("os.environ",{}), \
             patch("shutil.disk_usage",return_value=NS(free=42*run.GIB)):
            run.execute(options,suite,"fixture",{}, {})
            self.assertEqual(len(measured),13)
            self.assertFalse((target/"film").exists())
            options.stills_only=False
            run.execute(options,suite,"fixture",{}, {})
            self.assertEqual(measured,[j["id"] for j in suite["development"]])
            self.assertEqual(plan.data(target/"run.json")["film_quality_frames"],list(range(0,181,10)))

    def test_legacy_seed_can_be_extended_with_new_blocks(self):
        def initial(ctx,*args,**kw):
            entry=plan.samples(ctx.job)[0]
            ctx.bind_transport(dict(res=[8,8],view={},persistent=True,devices=["test"],backend="GPU",
                                    rt="ON",saved=ctx.cfg["saved"]))
            initial=np.full(ctx.shape,100/255,dtype="<f4")
            sha=raw_pair.linear_sha(initial)
            tag=ctx.label+"-ref00"
            dest=ctx.out.parents[1]/"tickets"/tag
            dest.mkdir()
            plan.write(dest/"cycles.json",dict(sample_range=list(entry),transport=ctx.identity,
                 ms=[1.],rgb_sha256=sha,denoised=False,adaptive=False,threshold=None))
            (dest/"cycles.log").write_text("legacy")
            plan.write(dest/"lease.json",dict(ticket=tag,take=1,end=4,held=3,valid=True,
                 device=False,events=[],competitors=[],commands=[dict(log="cycles.log",start=2,end=3,rc=0,flags=plan.FRESH)],
                 files={p.name:plan.digest(p) for p in dest.iterdir()}))
            ctx.reference_tickets.append(tag)
            plan.write(ctx.out/"cache.json",dict(origin=dict(revision=raw_cache.ORIGIN),
                 ranges=[entry],linear=sha,inputs=[sha]))
            return [entry],{sha},initial.astype(np.float64)*256
        with patch.object(raw_cache,"restore",side_effect=initial):
            _,ctx,doc=self.build()
            again=self.build()[1]
        self.assertEqual(doc["history"][-1]["per_arm"],512)
        self.assertEqual(self.calls,[9941,587+cycles_policy.STRIDE,9941+cycles_policy.STRIDE])
        self.assertEqual(ctx.refhash,again.refhash)

    def test_noisy_socket_semantics(self):
        normalized=NS(enabled=True,is_unavailable=False)
        noisy=NS(enabled=False,is_unavailable=True)
        layer=NS(use=True,update_render_passes=lambda:None)
        node=NS(scene=None,type="R_LAYERS",layer="Layer",name="Input",outputs={"Image":normalized,"Noisy Image":noisy})
        noisy.name="Noisy Image"
        dst=NS(node=NS(name="Mix"),identifier="B_Color",is_multi_input=False)
        class Links(list):
            def new(self,src,dst):
                dst.links=[NS(from_socket=src,is_muted=False,is_valid=True)]
        links=Links([NS(from_node=node,from_socket=noisy,to_socket=dst,is_muted=False)])
        sc=NS(cycles=NS(use_denoising=False),render=NS(use_compositing=True),
              view_layers={"Layer":layer},compositing_node_group=NS(links=links))
        class Layers(dict):
            def __iter__(self):
                return iter(self.values())
        sc.view_layers=Layers(sc.view_layers)
        mapping=raw_passes.bind(sc,True)
        self.assertIs(dst.links[0].from_socket,normalized)
        self.assertEqual(raw_passes.receipt(mapping,True),[["Input","Layer","Mix","B_Color"]])
        sc.cycles.use_denoising=True
        with self.assertRaisesRegex(ValueError,"unavailable"):
            raw_passes.bind(sc,False)
