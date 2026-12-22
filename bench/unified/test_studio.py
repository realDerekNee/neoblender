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
import cycles_policy
import leases
import plan
import quality
import run
import still_build
import still_parity
from types import SimpleNamespace


def dummy_scene():
    props={k:SimpleNamespace(default=v) for k,v in {"adaptive_threshold":.01,"adaptive_min_samples":0}.items()}
    c=SimpleNamespace(bl_rna=SimpleNamespace(properties=props),adaptive_threshold=.8,adaptive_min_samples=31,film_exposure=1.0)
    layer=SimpleNamespace(use=True,name="Layer",cycles=SimpleNamespace(use_denoising=False),update_render_passes=lambda:None)
    return SimpleNamespace(cycles=c,view_layers=[layer])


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

    def test_measured_cycles_and_raw_references(self):
        sc=dummy_scene()
        raw=cycles_policy.configure(sc,True)
        self.assertFalse(raw["use_denoising"] or raw["use_adaptive_sampling"])
        timed=cycles_policy.configure(sc,False)
        self.assertEqual(timed["adaptive_threshold"],.01)
        self.assertEqual(timed["layers"],[["Layer",True]])
        self.assertTrue(timed["use_denoising"] and timed["use_adaptive_sampling"])
        for key,value in (("denoiser","OPTIX"),("denoising_prefilter","FAST"),
                          ("film_exposure",float("nan")),("adaptive_threshold",0),("adaptive_min_samples",1),("layers",[["Layer",False]]),
                          ("denoising_use_gpu",False),("denoising_input_passes","RGB_ALBEDO"),
                          ("protocol","R22"),("use_sample_subset",True)):
            with self.assertRaises(ValueError):
                cycles_policy.validate({**timed,key:value},False)
        with self.assertRaises(ValueError):
            cycles_policy.validate(raw,False)
        for key in ("use_denoising","use_adaptive_sampling","use_sample_subset","protocol"):
            for record,ref in ((timed,False),(raw,True)):
                with self.assertRaises(ValueError):
                    cycles_policy.validate({k:v for k,v in record.items() if k!=key},ref)
        transport=dict(timed,layers=[["Layer",True,0]])
        cycles_policy.check_project(transport,timed,False)
        for key,value in (("adaptive_min_samples",5),("film_exposure",2),("adaptive_threshold",.2)):
            with self.assertRaises(ValueError):
                cycles_policy.check_project({**transport,key:value},timed,False)
        sc.cycles.bl_rna.properties["adaptive_threshold"].default=.05
        with self.assertRaises(ValueError):
            cycles_policy.configure(sc,False)

    def test_all_jobs_one_camera(self):
        native_caps=dict(phone_dark=256, perfume_glass=4096, speaker_light=32,
                         volume=1024, water=8192, film=96)
        for job in self.suite["development"]+self.suite["holdout"]:
            self.assertEqual(job["cycles"],native_caps[job["id"]] if job["backend"]=="native" else 32)
            samples=plan.samples(job)
            plan.complete(samples,job)
            with self.assertRaises(ValueError):
                plan.complete(samples+samples[:1],job)
            with self.assertRaises(ValueError):
                plan.complete(samples[1:],job)
            # No project read, including for never-opened holdouts.
            seeds=set(s[0] for s in samples)
            self.assertEqual(len(seeds),2)
            n=max(256,2*job["cycles"])
            for seed in seeds:
                entries=[p for p in samples if p[0]==seed]
                self.assertEqual([x for _,s,i,k in entries for x in range(i,i+k)], list(range(n)))
                self.assertTrue(all(s==n and k<=1024 for _,s,i,k in entries))
            cfg=engine.config(job,self.tmp,0,self.tmp)
            self.assertEqual(cfg["scene"],"integrated")
            if job["backend"]=="native":
                profile=engine.camera_input(dict(use_adaptive_sampling=True,adaptive_threshold=.01,adaptive_min_samples=0,film_exposure=1.),job["cycles"])
                cap,opts=engine.volume_camera.request(*job["size"],cfg["saved"],sampling=profile)
                self.assertEqual((cap,opts["NB_INSTANCED_NOISE"]),
                                 engine.volume_camera.release_policy.camera_precision(profile))
                self.assertTrue(profile["use_adaptive_sampling"])
                self.assertEqual((cap,opts["NB_INSTANCED_NOISE"]),(job["cycles"],.01))
                self.assertEqual(opts["NB_UNIFORM_CAMERA"],1)
                self.assertEqual(opts["NB_ADAPTIVE"],0)
            else:
                self.assertNotIn("frames",cfg) # the compositor interprets this key as a list
                self.assertEqual((cfg["profile"],job["cycles"]),("scene",32))

    def test_camera_request_replay(self):
        cfg = dict(use_adaptive_sampling=True,adaptive_threshold=.01,adaptive_min_samples=0,film_exposure=1.)
        profile = engine.camera_input(cfg,256)
        self.assertEqual(profile, engine.camera_input(dict(cfg, cycles=1, seed=5, id="new"),256))
        for bad in (False, 0, .05, -.1, 2, "0.1", float("nan")):
            with self.assertRaises(ValueError):
                engine.camera_input(dict(cfg, adaptive_threshold=bad),256)
        job = next(x for x in self.suite["development"] if x["backend"] == "native")
        saved = engine.config(job, self.tmp, 0, self.tmp)["saved"]
        cam = engine.volume_camera
        cap, opts = cam.request(7, 3, saved, sampling=profile)
        receipt = dict(cap=cap, target=opts["NB_INSTANCED_NOISE"], pilot=80,minimum=64,step=16,estimator="cycles_half",exposure=1.,
                       histogram=[0] * 80 + [21] + [0] * (cap - 80))
        self.assertEqual(cam.verify(receipt, 7, 3, cap, sampling=profile), 80)
        with self.assertRaises(ValueError):
            cam.verify(receipt, 7, 3, cap)
        with self.assertRaises(ValueError):
            cam.verify(dict(receipt, target=.17), 7, 3, cap, sampling=profile)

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
                run.machine_info(run.EXE)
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
        self.assertIn("画质按 19 帧抽样验收",(self.tmp/"SCORES.md").read_text())
        self.assertEqual(z["film_scope"],"画质按 19 帧抽样验收")
        self.assertTrue(all("geomean" not in r for r in z["groups"].values()))

    def test_layered_and_plain_arms_use_uniform_receipts(self):
        from test_paired_instance import PairedFrameTests
        fixture=PairedFrameTests()
        fixture.setUp()
        control,post=fixture.control,fixture.post
        control["transport"].update(use_denoising=True,use_adaptive_sampling=True,adaptive_threshold=.01)
        post["layer_samples"]["main"]=post["layer_traces"]["main"]["spp"]=32
        for trace in post["layer_traces"].values():
            hist=[0]*(trace["spp"]+1)
            n=trace["spp"]
            hist[n]=320*180
            receipt=dict(min=n,max=n,mean=n,histogram=hist,cap=n,minimum=64,step=16,pilot=n,target=.01,exposure=1.)
            trace.update(denoiser="metal_oidn",denoise_ms=[5,2,2],denoise_guides=True,noisy_guides=False, guide_prefilter="accurate", guide_normal="camera_forward_z",
                         metal_commands=dict(count=7,valid=True,max_ms=99.9),
                         sample_group=2,shared_filter=False,reconstructed_guides=True,
                         adaptive=dict(filter="inverse_cdf",detail="oidn",
                                       target=.01,estimator="cycles_half",tile=1,pilot=n,frames=[receipt]*3))
        job=next(x for x in self.suite["development"] if x["backend"]=="instance")
        ctx=engine.Frame(job,0,self.tmp,self.tmp,None,None,self.tmp)
        ctx.layers={"main":"a","edge":"b"}
        ctx.transport=dict(control["transport"],use_denoising=False,use_adaptive_sampling=False)
        ctx.w=320
        post["rows"][-1]["sha"]="abc"
        def bg(ticket,tag,script,opts,hook):
            self.assertEqual(opts["spp"],32)
            self.assertTrue(opts["use_denoising"] and opts["sampling_profile"]["use_adaptive_sampling"])
            self.assertTrue(all(opts[x] for x in ("guides","live_shared","denoise","uniform")))
            self.assertEqual(bool(hook),control["transport"]["compositor"])
            self.assertEqual(script.name,"composite.py" if hook else "plain_output.py")
            if hook:
                # Mirror the exclusive static-mask path used by constant_mask.prepare.
                dest=Path(opts["out"])
                with (dest/"static-0.exr").open("xb") as f:
                    f.write(str(opts["seed"]).encode())
                (dest/"2.rgb").write_text(str(opts["seed"]))
            return post
        ctx.bg=bg
        first,sha,times,means,latency=ctx.instanced(None,7,control)
        control["rows"][0]["seed"]=8
        for trace in post["layer_traces"].values():
            trace["seed"]=8
        second=ctx.instanced(None,8,control)[0]
        self.assertNotEqual(first.parent,second.parent)
        for seed,path in [(7,first),(8,second)]:
            self.assertEqual(path.read_text(),str(seed))
            self.assertEqual(path.with_name("static-0.exr").read_bytes(),str(seed).encode())
        control["rows"][0]["seed"]=7
        for trace in post["layer_traces"].values():
            trace["seed"]=7
        self.assertEqual(latency,99.9)
        self.assertEqual((sha,times,sorted(means)),("abc",[30,8,4],["edge","main"]))
        control["transport"]["compositor"]=False
        control["transport"]["layers"]=[["main",True,0]]
        ctx.layers={"main":"a"}
        post["trace"]=post["layer_traces"]["main"]
        self.assertEqual(ctx.instanced(None,7,control)[3],{"Combined":[32,32,32]})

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

    def test_native_guides_must_record_each_camera_transform(self):
        logs=(still_parity.OIDN+"\n")*3
        with self.assertRaisesRegex(ValueError,"camera-space"):
            still_parity.native_oidn(logs)
        still_parity.native_oidn(logs+(still_parity.NATIVE_NORMAL+"\n")*3)

    def test_still_shader_parity(self):
        with self.assertRaisesRegex(ValueError,"Accurate"):
            still_parity.oidn((still_parity.OIDN+"\n")*2)
        base="nb: embedded still base bytes=987 ok=true ms=1.200\n"
        runtime="hb: metal library 225.40 ms\n"
        source="nb: source still base cause=settings\n"
        self.assertEqual(still_parity.route(source+runtime,False)["loaded"],[])
        for log in ("",runtime,source,source+base,base.replace("true","false"),
                    base+"nb: packed directional lobe limit=2\n",
                    base.replace("base","packed"),source.replace("settings","unavailable")+runtime):
            with self.assertRaises(ValueError):
                still_parity.route(log,False)
        with self.assertRaises(ValueError):
            still_parity.route(base,True)
        a=dict(route=still_parity.route(base,False),hot=dict(seed=37),camera=[4,4,4],
               result=dict(frame=7),linear="a"*64,png="b"*64)
        b=dict(a,route=still_parity.route(runtime,True))
        self.assertEqual(still_parity.verdict(a,b),"exact")
        self.assertEqual(still_parity.verdict(a,dict(b,camera=[4,4,8])),"histogram-mismatch")
        for change in (dict(linear="1"*64),dict(png="2"*64),
                       dict(result=dict(frame=8)),dict(hot=dict(seed=85)),
                       dict(route=still_parity.route(runtime*2,True))):
            with self.assertRaises(ValueError):
                still_parity.verdict(a,{**b,**change})

    def test_synthetic_native_pair_and_replay(self):
        self.synthetic_replay("exact")

    def test_synthetic_noise_bounded(self):
        self.synthetic_replay("noise-bounded")

    def test_synthetic_lone_outlier(self):
        self.synthetic_replay("out-of-noise")

    def test_synthetic_changed_budget(self):
        self.synthetic_replay("histogram-mismatch")

    def test_synthetic_cmd_budget(self):
        self.synthetic_replay("command")

    def test_synthetic_unclean_reference(self):
        self.synthetic_replay("reference")

    def test_water_full_requested_cap_and_replay(self):
        self.synthetic_replay("exact",8192)

    def test_perfume_full_requested_cap_and_replay(self):
        self.synthetic_replay("exact",4096)

    def test_split_film_request_and_replay(self):
        self.synthetic_replay("exact",96)

    def test_phone_request_and_replay(self):
        self.synthetic_replay("exact",256)


    def test_film_quality_is_sampled_but_every_pair_is_timed(self):
        self.synthetic_replay("film",96)

    def verify_complete_timeline(self,job,value,report,runid):
        sampled=list(range(0,181,10))
        self.assertEqual((value["pairs"],value["timed_frames"],value["quality_pairs"]),(181,181,19))
        self.assertEqual(value["quality_frames"],sampled)
        self.assertEqual(value["passed_pairs"],19)
        self.assertEqual(value["source_verdicts"],{"exact":19})
        self.assertEqual(value["neo_hot"],sum(range(5,186)))
        self.assertEqual(value["cycles_hot"],2*value["neo_hot"])
        self.assertEqual(value["ratio"],2)
        self.assertEqual(report["quality_scope"],"画质按 19 帧抽样验收")
        self.assertFalse(report["external_release"])
        plan_with_fixture=dict(self.suite,development=[job if j["id"]=="film" else j
                                                      for j in self.suite["development"]])
        run.publish(self.tmp,plan_with_fixture,runid)
        printed=next(s for s in (self.tmp/"SCORES.md").read_text().splitlines() if s.startswith("|film|"))
        self.assertIn("|19/19|",printed)
        self.assertIn("画质按 19 帧抽样验收",printed)
        folder=self.tmp/job["id"]
        for i in range(181):
            path=folder/f"{i:03}"
            row=plan.data(path/"seed-0.json")
            self.assertEqual(row["timing_only"],i not in sampled)
            self.assertEqual((path/"reference.json").exists(),i in sampled)
            self.assertEqual((path/"detail-0.png").exists(),i in sampled)
            self.assertEqual((self.tmp/f"tickets/film-{i:03}-pair0-source").is_dir(),i in sampled)
            if i in sampled:
                self.assertEqual(row["temporal"]["previous_sample"],i-10 if i else None)
                self.assertEqual(row["temporal"]["interval_frames"],10 if i else None)
            else:
                self.assertNotIn("passed",row)
        # A frame missing from the 162 timing-only receipts must still fail the entire film.
        (self.tmp/"tickets/film-001-pair0/lease.json").unlink()
        with self.assertRaises(FileNotFoundError):
            quality.result(job,self.tmp,plan.checksum(runid))

    def synthetic_replay(self,case,cap=1024):
        src=self.tmp/"test.nb"
        src.write_text("offline fixture")
        job=dict(id="volume",size=[32,24],seeds=[37,85],ref=max(512,4*cap),cycles=cap,frames=1,backend="native",
                 source=src.name,volume=True,ir="test.json")
        movie=case=="film"
        if movie:
            job.update(id="film",frames=181,seeds=[0],reference_seed=587,volume=False)
        base=self.tmp/job["id"]
        base.mkdir()
        (self.tmp/".scratch").mkdir()
        q=leases.Queue(self.tmp)
        q.lock=self.tmp/".gpu-bench.lock"
        (self.tmp/".gpu-queue").mkdir()
        def fake(t,tag,args,env):
            plan.independent(env)
            t.meta["commands"].append(dict(rc=0,start=t.meta["take"],end=t.meta["take"],
                                           log=tag+".log",argv=list(map(str,args)),
                                           flags={k:v for k,v in env.items() if k.startswith(("NB_","HB_")) or k=="SEED"}))
            f=.3+np.indices((24,32))[1][:,:,None]/100+np.arange(3)/10
            if tag=="native":
                self.assertEqual(args[3:7],[32,24,cap,3])
                self.assertEqual(float(env["NB_INSTANCED_NOISE"]),.01)
                self.assertEqual(env["NB_CAMERA_MIN_SAMPLES"],"0")
                self.assertEqual(env["NB_UNIFORM_CAMERA"],"1")
                self.assertEqual(env["NB_STILL_SIMPLE_DIFFUSE"],"1")
                if env["NB_STILL_METALLIB"]=="0":
                    f[0,0,0]+={"noise-bounded":.0001,"out-of-noise":.0022}.get(case,0)
                f.astype("<f4").tofile(Path(args[-1])/f"test_{cap}spp.f32")
                receipt=dict(target=.01,cap=cap,pilot=80,minimum=64,step=16,exposure=1.,estimator="cycles_half",histogram=[0]*80+[768]+[0]*(cap-80))
                replay=env["NB_STILL_METALLIB"]=="0"
                Image.fromarray((f*100).astype(np.uint8)).save(Path(args[-1])/f"test_{cap}spp.png")
                frame=int(env["NB_BENCH_FRAME"]) if movie else 0
                row=dict(first_ms=999 if replay else 11,frame=frame if movie else 1,w=32,h=24,spp=cap,
                         device="metal",denoise=True,denoiser="oidn-quality-metal")
                receipt_log=("hb: metal library 18.00 ms\nnb: source still simple cause=forced\nhb: metal library 42.00 ms\n"
                             if replay else "nb: embedded still base bytes=80 ok=true ms=1\nnb: embedded still simple bytes=78 ok=true ms=0.9\n")
                if replay and case=="histogram-mismatch":
                    receipt["histogram"][80]=704
                    receipt["histogram"][96]=64
                if env["SEED"]=="85":
                    self.assertFalse(replay)
                    receipt_log="nb: source still base cause=settings\nhb: metal library 27 ms\n"
                hot=dict(seed=int(env["SEED"]),cap=cap,ms=[502,998] if replay else [4+frame,6+frame])
                log=((still_parity.NATIVE_NORMAL+"\n"+still_parity.OIDN+"\n")*3+receipt_log+"NB_SCENE_EFFECTIVE "+env["NB_SCENE_TRANSPORT"]+"\n"+
                     ("CAMERA_RECEIPT "+json.dumps(receipt)+"\n")*3+
                     ('NB_METAL_COMMANDS {"count":5,"max_ms":30.1,"valid":true}\n')*3+
                     "".join("NB_OIDN_COMMANDS "+json.dumps(dict(pid=7,call=n,count=5,command=2,
                              max_ns=41_000_000,valid=True))+"\n" for n in (1,2,3))+
                     "BENCH_HOT "+json.dumps(hot)+"\n"+json.dumps(row))
                if replay and case=="command":
                    log=log.replace("30.1,","100.0,")
                (t.path/"native.log").write_text(log)
                return log
            cfg=json.loads(args[-1])
            frame=cfg["frame"]
            view=dict(frame=frame) if movie else {}
            if cfg["task"]=="cycles":
                first=cfg["range"][0]==job.get("reference_seed",233)
                offset=cfg["range"][2]
                if not cfg["reference"]:
                    self.assertEqual(cfg["range"][1:],[cap,0,cap])
                delta=((-1 if first else 1)*(.001+offset/2**25 if offset else .003) if cfg["reference"] else np.indices((24,32))[0][:,:,None]%2*.002)
                if case=="reference" and cfg["reference"]:
                    delta*=20
                (f+delta).astype("<f4").tofile(cfg["dest"])
                sc=dummy_scene()
                _,sc.cycles.samples,offset,count=cfg["range"]
                sampling=cycles_policy.configure(sc,cfg["reference"],(offset,count) if count!=sc.cycles.samples else None)
                row=dict(sample_range=cfg["range"],sampling=sampling,denoised=sampling["use_denoising"],
                         adaptive=sampling["use_adaptive_sampling"],threshold=sampling["adaptive_threshold"],
                         transport=dict(saved=cfg["saved"],res=[32,24],view=view,backend="GPU",rt="ON",
                                        persistent=True,devices=["test"]),
                         ms=[15,9+frame*2,11+frame*2][:cfg["runs"]],rgb_sha256=plan.digest(cfg["dest"]))
            else:
                for data,_,target in cfg["images"]:
                    arr=np.fromfile(data,dtype="<f4").reshape(24,32,3)
                    Image.fromarray((arr*100+.5).astype(np.uint8)).save(target)
                row=dict(view=view,count=len(cfg["images"]))
            return "UNIFIED_BLENDER_02f0899d78e3\nRESULT "+json.dumps(row)
        runid={"revision":"offline","host":{}}
        with patch("leases.competitors",return_value=[]),patch("leases.device_messages",return_value=[]),\
             patch("run.shutil.disk_usage",return_value=SimpleNamespace(free=25*run.GIB)), \
             patch.object(leases.Ticket,"call",fake):
            if case=="reference":
                # An unconverged pair must request more raw samples, and
                # this fixture repeats a hash instead of rendering fresh ones.
                with self.assertRaisesRegex(ValueError,"reference samples repeated"):
                    run.run_job(job,self.tmp,self.tmp,q,runid,Path("fake"))
                self.assertFalse(list((self.tmp/"tickets").glob("*-pair*")))
                return
            run.run_job(job,self.tmp,self.tmp,q,runid,Path("fake"))
        value=quality.result(job,self.tmp,plan.checksum(runid))
        report=run.card(self.tmp,{"development":[job],"holdout":[]},plan.checksum(runid))[0]
        self.assertEqual(report["timed_cap"],cap)
        self.assertEqual(report["ratio"],value["ratio"])
        self.assertEqual(report["budget"]["metal_ms"],value["max_command_ms"])
        self.assertEqual(report["budget"]["oidn"]["timed"]["ms"],41.)
        self.assertEqual(report["budget"]["oidn"]["source"]["ms"],41.)
        self.assertGreater(report["budget"]["held_s"],0)
        if movie:
            return self.verify_complete_timeline(job,value,report,runid)
        if case=="command":
            self.assertEqual(report["budget"]["violations"],
                             [dict(ticket="volume-000-pair37-source",reason="Metal command >= 100 ms",ms=100.)])
        if case in ("histogram-mismatch","out-of-noise","command","reference"):
            self.assertIsNone(value["ratio"])
            self.assertIn({"command":"Metal command","reference":"PSNR"}.get(case,case),value["reason"])
            return
        self.assertEqual(value["source_verdicts"],{case:1,"source-only":1})
        self.assertEqual(value["ratio"],2)
        if case=="noise-bounded":
            probe=self.tmp/"tickets/volume-000-pair37-source/pixels.json"
            self.assertEqual(plan.data(probe)["linear_changed"],1)
            probe.write_text("{}")
            with self.assertRaisesRegex(ValueError,"changed ticket evidence"):
                quality.result(job,self.tmp,plan.checksum(runid))
            return
        self.assertEqual((value["neo_first"],value["neo_hot"]),(11,5))
        self.assertEqual((value["verified_metallib_pairs"],value["source_only_pairs"]),(1,1))
        timed=plan.data(self.tmp/"volume/000/seed-37.json")
        old=dict(timed["cycles_sampling"],protocol="R22")
        with self.assertRaisesRegex(ValueError,"timing profile"):
            quality.timed_evidence(self.tmp,timed["ticket"],job,dict(timed,cycles_sampling=old),{})
        proof=self.tmp/"tickets/volume-000-pair37-source/native.log"
        original=proof.read_bytes()
        proof.write_bytes(original+b"tamper")
        with self.assertRaisesRegex(ValueError,"changed ticket evidence"):
            quality.result(job,self.tmp,plan.checksum(runid))
        proof.write_bytes(original)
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
