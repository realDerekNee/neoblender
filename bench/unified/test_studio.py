"""Offline negative and positive controls. No Blender, renderer, external lock, or actual scene."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import engine
import leases
import plan
import quality
import run
import still_build


class Studio(unittest.TestCase):
    def setUp(self):
        self.root=tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.tmp=Path(self.root.name)
        self.suite=plan.sequence()

    def test_native_metallib_build_identity(self):
        def profile(chip):
            host = {"platform_UUID":"test-host", "chip_type":chip}
            return json.dumps({"SPHardwareDataType":[host]})
        def fingerprint(chip, sdk="27.0"):
            with patch("still_build.platform.machine",return_value="arm64"), \
                 patch("still_build.subprocess.check_output",side_effect=[profile(chip), "metal 4", sdk]):
                return still_build.host_key()
        key = fingerprint("Apple M5 Max")
        self.assertEqual(len(key),64)
        self.assertNotEqual(key,fingerprint("Apple M4 Pro"))
        self.assertNotEqual(key,fingerprint("Apple M5 Max","27.1"))
        receipt=still_build.validate(key+":80:79:78",key)
        self.assertEqual(receipt["bytes"],dict(base=80,packed=79,simple=78))
        for invalid in ("unverified", "f"*64+":80:79:78", key+":80:79:0",
                        key+":80:79", key+":80:79:MTLB"):
            with self.assertRaises(ValueError):
                still_build.validate(invalid,key)

    def test_override_by_either_name_denied(self):
        with patch.dict(os.environ,{"NB_STILL_EXACT_GUIDES":"1","HB_STILL_EXACT_GUIDES":"1",
                                    "NB_INSTANCED_NOISE":"0.635","NB_STILL_SPECIALIZE":"1",
                                    "NB_STILL_SIMPLE_DIFFUSE":"0","NB_STILL_GUIDED_CHROMA":"1",
                                    "NB_STILL_BUMP_VISIBILITY":"1","NB_STILL_NESTED_FACES":"1",
                                    "NB_INSTANCED_DETAIL":"1"}):
            env=engine.flags(self.tmp)
            plan.independent(env)
            self.assertNotIn("NB_INSTANCED_NOISE",env)
            self.assertNotIn("NB_STILL_SPECIALIZE",env)
            self.assertEqual(env["NB_STILL_SIMPLE_DIFFUSE"],"1")
            for key in ("NB_STILL_GUIDED_CHROMA",
                        "NB_STILL_BUMP_VISIBILITY","NB_STILL_NESTED_FACES","NB_INSTANCED_DETAIL"):
                self.assertEqual(env[key],"0")
            for k in plan.FRESH:
                with self.assertRaises(ValueError):
                    plan.independent({**env,k:"1"})

    def test_all_jobs_one_camera(self):
        for job in self.suite["development"]+self.suite["holdout"]:
            samples=plan.samples(job)
            plan.complete(samples,job)
            with self.assertRaises(ValueError):
                plan.complete(samples+samples[:1],job)
            with self.assertRaises(ValueError):
                plan.complete(samples[1:],job)
            # No project read, including for never-opened holdouts.
            cfg=engine.config(job,self.tmp,0,self.tmp)
            self.assertEqual(cfg["scene"],"integrated")
            if job["backend"]=="native":
                cap,opts=engine.volume_camera.request(*job["size"],cfg["saved"])
                self.assertEqual((cap,opts["NB_INSTANCED_NOISE"]),(48,.17))
                self.assertEqual(opts["NB_UNIFORM_CAMERA"],1)
                self.assertEqual(opts["NB_ADAPTIVE"],0)
            else:
                self.assertNotIn("frames",cfg) # the compositor interprets this key as a list
                self.assertEqual((cfg["profile"],job["cycles"]),("scene",32))

    def test_unchanged_registration(self):
        doc=plan.data(plan.INTEGRATED/"detail_regions.json")
        for job in self.suite["development"]:
            source=job.get("blend_sha256",job["source_sha256"])
            res=next((v["res"] for v in doc["scenes"].values() if v["source"]==source),[480,320])
            w,h=job.get("size",res)
            arr=np.broadcast_to(np.array([3,1,0],np.uint8),(h,w,3))
            boxes=plan.regions(job,arr)
            self.assertGreaterEqual(len(boxes),4)
            self.assertEqual(len(boxes),len({tuple(b) for b in boxes}))
            self.assertTrue(all(x+w0<=w and y+h0<=h for _,x,y,w0,h0 in boxes))

    def test_calibrated_edges_and_rmse(self):
        def rgb(value,offset=0):
            z=np.full((8,10,3),offset,np.uint8)
            z[:,2:5]+=value
            return z
        for n,c,bias,expect in [(74,76,0,True),(73,76,0,False),(90,105,0,True),
                                (89,105,0,False),(91,95,0,False),(95,95,0,True)]:
            row,=quality.crop_results([("test",0,0,10,8)],rgb(n),rgb(c,35 if c in (76,105) else bias),rgb(100))
            self.assertEqual(row["passed"],expect)
        row,=quality.crop_results([("flat",0,0,10,8)],rgb(0),rgb(0),rgb(0))
        self.assertTrue(row["passed"] and row["flat_exact"])
        self.assertIsNone(row["neo_projection"])
        row,=quality.crop_results([("flat",0,0,10,8)],rgb(0,1),rgb(0,3),rgb(0))
        self.assertTrue(row["rmse_pass"])
        self.assertFalse(row["passed"] or row["flat_exact"])

    def test_motion_and_order(self):
        a=np.zeros((6,8,3),np.uint8)
        b=a+40
        base,prev=quality.temporal([a,a,a],None)
        self.assertTrue(base["passed"])
        m,_=quality.temporal([a,b,b],prev)
        self.assertFalse(m["passed"])
        self.assertEqual(m["errors"]["moving_mae"],[40,0])
        self.assertEqual(m["errors"]["adjacent_mse"],[1600,0])

    def test_lease_private_inode_cleanup(self):
        (self.tmp/".gpu-queue").mkdir()
        lock=self.tmp/".gpu-bench.lock"
        with self.assertRaises(ZeroDivisionError):
            with leases.lease(lock):
                self.assertEqual(int(lock.read_text()),os.getpid())
                raise ZeroDivisionError()
        self.assertFalse(lock.exists())
        self.assertFalse(list((self.tmp/".gpu-queue").iterdir()))

    def test_no_device_no_holdout(self):
        with patch("run.subprocess.check_output",return_value='{"SPHardwareDataType":[{"machine_name":"Mac mini"}]}'):
            with self.assertRaises(ValueError):
                run.studio_info(run.EXE)
        opt=type("Options",(),dict(freeze="x",output=self.tmp,action="holdout",holdouts=self.tmp))
        for freeze in (None,"x"):
            with self.assertRaises(ValueError):
                run.select_stage(opt,self.suite,dict(revision="x",freeze=freeze))

    def test_stop_after_two(self):
        q=leases.Queue(self.tmp)
        q.lock=self.tmp/".gpu-bench.lock"
        (self.tmp/".gpu-queue").mkdir()
        with patch("leases.competitors",return_value=[]),patch("leases.device_messages",return_value=["GPU Hang"]):
            for n,exc in [(1,ValueError),(2,leases.StopDevice)]:
                with self.assertRaises(exc):
                    with q.take(f"case{n}") as t:
                        t.meta["commands"].append(dict(tag="fake"))
        self.assertFalse(q.lock.exists())
        self.assertEqual(q.streak,2)

    def test_partial_report_has_no_aggregate(self):
        run.publish(self.tmp,self.suite,dict(revision="mock"))
        z=plan.data(self.tmp/"SCORES.json")
        self.assertEqual(len(z["scenes"]),18)
        self.assertFalse(z["all_won"])
        self.assertTrue(all("geomean" not in r for r in z["groups"].values()))

    def test_layered_and_plain_arms_use_uniform_receipts(self):
        from test_paired_instance import PairedFrameTests
        fixture=PairedFrameTests()
        fixture.setUp()
        control,post=fixture.control,fixture.post
        post["layer_samples"]["main"]=post["layer_traces"]["main"]["spp"]=plan.CAMERA_CAP
        for trace in post["layer_traces"].values():
            hist=[0]*(trace["spp"]+1)
            hist[4]=hist[8]=320*90
            receipt=dict(min=4,max=8,mean=6,histogram=hist)
            trace.update(denoiser="metal_oidn",denoise_ms=[5,2,2],denoise_guides=True,noisy_guides=True,
                         sample_group=2,shared_filter=False,reconstructed_guides=True,
                         adaptive=dict(filter="inverse_cdf",detail="sample_confidence",
                                       target=plan.NOISE_TARGET,tile=8,pilot=4,frames=[receipt]*3))
        job=next(x for x in self.suite["development"] if x["backend"]=="instance")
        ctx=engine.Frame(job,0,self.tmp,self.tmp,None,None,self.tmp)
        ctx.layers={"main":"a","edge":"b"}
        ctx.transport=control["transport"]
        ctx.transport["use_denoising"]=False
        ctx.w=320
        post["rows"][-1]["sha"]="abc"
        def bg(ticket,tag,script,opts,hook):
            self.assertEqual(opts["spp"],48)
            self.assertTrue(all(opts[x] for x in ("guides","live_shared","denoise","uniform")))
            self.assertEqual(bool(hook),ctx.transport["compositor"])
            self.assertEqual(script.name,"composite.py" if hook else "plain_output.py")
            return post
        ctx.bg=bg
        _,sha,times,means=ctx.instanced(None,7,control)
        self.assertEqual((sha,times,sorted(means)),("abc",[30,8,4],["edge","main"]))
        ctx.transport["compositor"]=False
        ctx.transport["layers"]=[["main",True,0]]
        ctx.layers={"main":"a"}
        post["trace"]=post["layer_traces"]["main"]
        self.assertEqual(ctx.instanced(None,7,control)[3],{"Combined":[6,6,6]})

    def test_holdout_metadata_order_and_calibration(self):
        self.assertEqual([job["title"] for job in self.suite["holdout"]],
                         ["Gaku","Red Autumn Forest","White Lands","Overgrown"])
        from detail_gate import edge_pass
        from fractions import Fraction
        for e in (1,50,100,2**45+103):
            for c in (-1,e//2,e,2*e):
                for n in (c-e//50,c-e//50-1,e*9//10,e*9//10+1):
                    self.assertEqual(edge_pass(n,c,e),Fraction(n,e)>=min(Fraction(9,10),Fraction(c,e)-Fraction(1,50)))
        self.assertIsNone(edge_pass(0,0,0))

    def test_synthetic_native_pair_and_replay(self):
        src=self.tmp/"test.nb"
        src.write_text("offline fixture")
        job=dict(id="volume",size=[32,24],seeds=[37,85],ref=1024,cycles=1024,frames=1,backend="native",
                 source=src.name,volume=True,ir="test.json",threshold=0,denoise=False)
        base=self.tmp/"volume"
        base.mkdir()
        (self.tmp/".scratch").mkdir()
        q=leases.Queue(self.tmp)
        q.lock=self.tmp/".gpu-bench.lock"
        (self.tmp/".gpu-queue").mkdir()
        def fake(t,tag,args,env):
            plan.independent(env)
            t.meta["commands"].append(dict(rc=0,start=t.meta["take"],end=t.meta["take"],
                                           log=tag+".log",flags=plan.FRESH))
            f=.3+np.indices((24,32))[1][:,:,None]/100+np.arange(3)/10
            if tag=="native":
                self.assertEqual(args[3:7],[32,24,48,3])
                self.assertEqual(env["NB_STILL_SIMPLE_DIFFUSE"],"1")
                f.astype("<f4").tofile(Path(args[-1])/"test_48spp.f32")
                receipt=dict(target=.17,cap=48,pilot=4,histogram=[0]*4+[768]+[0]*44)
                row=dict(first_ms=11,w=32,h=24,spp=48,device="metal",denoise=True,denoiser="oidn-quality-metal")
                return ("NB_SCENE_EFFECTIVE "+env["NB_SCENE_TRANSPORT"]+"\n"+
                        ("CAMERA_RECEIPT "+json.dumps(receipt)+"\n")*3+
                        "BENCH_HOT "+json.dumps(dict(seed=int(env["SEED"]),cap=48,ms=[4,6]))+"\n"+json.dumps(row))
            cfg=json.loads(args[-1])
            if cfg["task"]=="cycles":
                first=cfg["range"][2]
                delta=((-1 if first else 1)*.002 if cfg["reference"] else np.indices((24,32))[0][:,:,None]%2*.002)
                (f+delta).astype("<f4").tofile(cfg["dest"])
                row=dict(sample_range=cfg["range"],transport=dict(saved=cfg["saved"],res=[32,24],view={}),
                         ms=[15,9,11][:cfg["runs"]],rgb_sha256=plan.digest(cfg["dest"]))
            else:
                for data,_,target in cfg["images"]:
                    arr=np.fromfile(data,dtype="<f4").reshape(24,32,3)
                    Image.fromarray((arr*100+.5).astype(np.uint8)).save(target)
                row=dict(view={},count=len(cfg["images"]))
            return "UNIFIED_BLENDER_02f0899d78e3\nRESULT "+json.dumps(row)
        runid={"revision":"offline"}
        with patch("leases.competitors",return_value=[]),patch("leases.device_messages",return_value=[]),\
             patch.object(leases.Ticket,"call",fake):
            run.run_job(job,self.tmp,self.tmp,q,runid,Path("fake"))
        value=quality.result(job,self.tmp,plan.checksum(runid))
        self.assertEqual(value["ratio"],2)
        self.assertFalse(list((self.tmp/".scratch").iterdir()))
        with self.assertRaises(ValueError):
            quality.result(job,self.tmp,"other")
        ref=base/"000"/"reference.json"
        content=ref.read_bytes()
        ref.write_bytes(content+b" ")
        with self.assertRaisesRegex(ValueError,"changed score evidence"):
            quality.result(job,self.tmp,plan.checksum(runid))
        ref.write_bytes(content)
        p=base/"000"/"seed-85.json"
        row=plan.data(p)
        row["fresh"]=False
        plan.write(p,row)
        with self.assertRaises(ValueError):
            quality.result(job,self.tmp,plan.checksum(runid))
