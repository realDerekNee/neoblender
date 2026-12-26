"""Exact same-ticket worker pairs. The file type alone selects the renderer."""
import filecmp
import json
import os
from pathlib import Path
import sysconfig

import numpy as np

from plan import (HERE, ROOT, INTEGRATED, HUGE, VERSION, check, clean_env,
                  data, digest, write, camera_plan, quality_frames)
from paired_instance import check_pair, read, warm
from scene_profile import flag, require_effective
import volume_camera
import still_parity
import cycles_policy
import raw_pair
from release_policy import select_backend

STAMP = ("import bpy; assert bpy.app.version_string=='5.3.0' and "
         "bpy.app.build_hash.decode()=='02f0899d78e3'; print('UNIFIED_BLENDER_02f0899d78e3')")


def camera_input(cfg, cap):
    """The same active sampling request passed to the two renderers before timing."""
    target=cfg["adaptive_threshold"]
    cycles_policy.assert_threshold(target)
    check(cfg["use_adaptive_sampling"] is True, "inactive timing camera")
    return dict(use_adaptive_sampling=True, adaptive_threshold=target, samples=cap,
                adaptive_min_samples=cfg["adaptive_min_samples"], film_exposure=cfg["film_exposure"])


def flags(scratch):
    base=clean_env()
    if "UNIFIED_OIDN_FILE" in base:
        base["NB_OIDN_LIB"]=base.pop("UNIFIED_OIDN_FILE")
    return dict(base, NB_MATERIAL_NODES="1", NB_PACK_IMAGES="1", NB_LARGE_ATLAS="1",
                NB_CLAMP_INDIRECT="1", NB_PHYSICS_REFERENCE="0", INTEGRATED_FOOTPRINT="1",
                **still_parity.DEFAULTS,
                NB_GUIDE_BOUNDED="1", NB_GUIDE_COMPACT="4",
                TMPDIR=str(scratch))


def jsonlines(text, prefix):
    return [json.loads(line[len(prefix):]) for line in text.splitlines() if line.startswith(prefix)]


def blender(ticket, exe, tag, script, job, env, hook=None):
    args = [exe, "-b", "--factory-startup", "-Y", "-t", "6", "--python-exit-code", "1",
            "--python-expr", STAMP, "-P", HERE/"still_output.py"]
    if hook:
        args.extend(["-P", INTEGRATED/"compat"/hook])
    args.extend(["-P",script,"--",json.dumps(job)])
    log = ticket.call(tag,args,env)
    check("UNIFIED_BLENDER_02f0899d78e3" in log.splitlines(), "wrong Blender")
    result, = jsonlines(log, "RESULT ")
    write(ticket.path/(tag+".json"), result)
    return result


def config(job, assets, frame, scratch):
    source = assets / job["source"]
    instance = select_backend(source)=="instanced"
    check(instance == (job["backend"]=="instance"), "inconsistent input and renderer")
    cfg = dict(scene="integrated", profile="scene", scratch=str(scratch))
    if instance:
        cfg.update(height=job["height"],blend=str(source))
    else:
        cfg.update(frames=job["frames"],frame=frame,size=job["size"],volume=job["volume"],cycles=job["cycles"])
        if "blend" in job:
            cfg["blend"] = str(assets/job["blend"])
        else:
            cfg["ir"]=str(assets/job["ir"])
        saved = data(HERE/"controls.json")[job["id"]]
        flag(saved)
        cfg["saved"] = saved
    return cfg


class Frame:
    def __init__(self, job, frame, folder, scratch, queue, exe, assets):
        self.job,self.frame,self.out,self.temp,self.queue,self.exe = job,frame,folder,scratch,queue,exe
        self.source = assets/job["source"]
        self.cfg = config(job,assets,frame,scratch)
        self.env = flags(scratch)
        self.instance = job["backend"]=="instance"
        self.label = f"{job['id']}-{frame:03}"
        self.reference_tickets = []

    def bg(self, ticket, tag, script, opts, hook=None):
        return blender(ticket,self.exe,tag,script,dict(self.cfg, **opts),self.env,hook)

    def cycles(self, ticket, entry, reference):
        seed,n,offset,count = entry
        runs=1 if reference else 3
        if self.instance:
            check(offset==0 and count==n,"partial layer compositor")
            row=self.bg(ticket,"cycles",HUGE/"project.py",
                        dict(src=str(self.source),backend="cycles",rigs=False,debug=False,
                             dest=str(self.temp),compositor="project",sweep=f"{n}:{seed}:{runs}",
                             cycles_control=True,unified=True,cycles_protocol=cycles_policy.POLICY,
                             timing_samples=self.job["cycles"],reference=reference))
            t=row["transport"]
            check(row["blender"]=="5.3.0" and row["version"]==VERSION and row["persistent"]
                  and t["backend"]=="GPU" and t["rt"]=="ON" and t["devices"]
                  and t.get("use_sample_subset") is False, "unexpected Cycles mode")
            cycles_policy.check_project(t,row["sampling"],reference)
            r,=row["rows"]
            check((r["seed"],r["spp"])==(seed,n),"wrong project control")
            path=self.temp/f"{n}-{seed}.rgb"
            ident={k:row[k] for k in ("version","configured","project_device","transport")}
        else:
            path=self.temp/"cycles.rgb"
            row=self.bg(ticket,"cycles",HERE/"blender_job.py",
                        dict(task="cycles",dest=str(path),reference=reference,range=entry,runs=runs,
                             cycles_protocol=cycles_policy.POLICY))
            cycles_policy.validate(row["sampling"],reference)
            check(tuple(row["sample_range"])==entry and row["transport"]["saved"]==self.cfg["saved"]
                  and row["transport"]["backend"]=="GPU" and row["transport"]["rt"]=="ON"
                  and row["transport"]["persistent"] and row["transport"]["devices"],
                  "bad Cycles sample receipt")
            r=row
            ident=row["transport"]
            t=ident
        check(len(r["ms"])==runs and all(x>0 and np.isfinite(x) for x in r["ms"]),"missing clocks")
        if not reference:
            check(hasattr(self,"identity") and (n,offset,count)==(self.job["cycles"],0,self.job["cycles"]),
                  "missing raw reference or changed timing cap")
            self.sampling=camera_input(row["sampling"],n)
        self.bind_transport(ident)
        return row,r,path

    def bind_transport(self,ident):
        def stable(v):
            return dict(v,transport=cycles_policy.static_transport(v["transport"])) if self.instance else v
        if hasattr(self,"identity"):
            check(stable(ident)==stable(self.identity),"controls changed since first reference")
            return
        self.identity=ident
        t=ident["transport"] if self.instance else ident
        self.transport=t
        self.w,self.h=t["res"]
        self.shape=(self.h,self.w,3)
        self.view=({k:t[k] for k in ("camera","frame","view","look","exposure","gamma")}
                   if self.instance else t["view"])

    def display(self, ticket, tag, files):
        images=[(str(path),digest(path),str(self.out/(name+".png"))) for name,path in files]
        result=self.bg(ticket,tag,HERE/"blender_job.py",
                       dict(task="display",images=images,view=self.view,size=[self.w,self.h],frames=self.job["frames"]))
        check(result["view"]==self.view and result["count"]==len(files),"incomplete display conversion")

    def reference(self, registered=None, studio=None, cache=None):
        if cache is None:
            raw_pair.acquire(self,registered,studio)
        else:
            from reference_cache import Entry
            Entry(cache,self,studio).load(self,registered,materialize=True)
        if self.instance:
            self.capture()

    def capture(self):
        self.layers={}
        for i,(name,active,_) in enumerate(self.transport["layers"]):
            if not active:
                continue
            folder=self.temp/f"layer{i}"
            folder.mkdir()
            with self.queue.take(self.label+f"-export{i}") as t:
                # Cached Cycles pixels are independent of the Neo mesh and BSDF layout.
                # Re-evaluate the source layer even when its reference is already ready.
                row=self.bg(t,"capture",HUGE/"instanced.py",
                            dict(view_layer=name,out=str(folder),bulk_mesh=True,edits=None,seal=False,
                                 base=None,incremental=False,reuse_from=None,
                                 pillow=sysconfig.get_paths()["purelib"]), "instance_entry.py")
            check("restored" in row and row["restored"] is None and not (folder/"delta.json").exists(),
                  "expected a fresh Neo tangent and material capture")
            for artifact in ("native.json","controls.json","corners.bin"):
                path=folder/artifact
                check(path.is_file() and not path.is_symlink(),"incomplete Neo capture "+artifact)
            self.layers[name]=str(folder)
        check(self.layers and (self.transport["compositor"] or len(self.layers)==1),"invalid layer coverage")

    def instanced(self,t,seed,control):
        # Only the timed Cycles request supplies the adaptive settings.
        timed=dict(control["transport"],samples=control["rows"][0]["spp"])
        cap,guides=camera_plan(timed)
        active=timed["compositor"]
        # The frame scratch is shared across seeds. Each compositor launch
        # must build its static masks in a fresh output directory.
        dest=self.temp
        if active:
            dest=self.temp/f"post-{seed}"
            dest.mkdir()
        post=self.bg(t,"post",HUGE/("composite.py" if active else "plain_output.py"),
                     dict(live=True,live_shared=True,denoise=guides,guides=guides,uniform=True,
                          sampling_profile=timed,
                          use_denoising=timed["use_denoising"],seed=seed,width=self.w,spp=cap,
                          count=3,layer_sources=self.layers,source=next(iter(self.layers.values())),
                          out=str(dest),compositor="project"),"compositor_entry.py" if active else None)
        check_pair(control,post,cap,seed,guides,guides,True)
        traces=post["layer_traces"] if active else {"Combined":post["trace"]}
        # A separate R5 glass diagnostic can report a different reconstruction.
        # Never accept that binary as the standard unified run.
        check(all(not tr.get("optical_tree") and not tr.get("optical_reconstruction")
                  and tr["adaptive"]["detail"]=="oidn" for tr in traces.values()),
              "isolated diagnostic in the unified run")
        means={k:[fr["mean"] for fr in tr["adaptive"]["frames"]] for k,tr in traces.items()}
        timings=[r["ms"] for r in post["rows"]]
        latency=still_parity.metal_max([tr["metal_commands"] for tr in traces.values()])
        return dest/"2.rgb",post["rows"][-1]["sha"],timings,means,latency

    def native(self,t,seed,witness=False):
        # Never accept a stale film from another seed or from the other compiler.
        dest=self.temp/(f"source-{seed}" if witness else f"embedded-{seed}")
        dest.mkdir()
        profile=self.sampling
        cap,opts=volume_camera.request(self.w,self.h,self.cfg["saved"],sampling=profile)
        env=dict(self.env,**{k:str(v) for k,v in opts.items()},SEED=str(seed))
        if self.job["frames"]>1:
            env["NB_BENCH_FRAME"]=str(self.frame)
        env["NB_STILL_METALLIB"]="0" if witness else "1"
        args=[ROOT/"target/release/examples/gpu_bench","still",self.source,self.w,self.h,cap,3,dest]
        log=t.call("native",args,env)
        still_parity.native_oidn(log)
        require_effective(log,self.cfg["saved"])
        rows=jsonlines(log,"CAMERA_RECEIPT ")
        means=[volume_camera.verify(r,self.w,self.h,cap,sampling=profile) for r in rows]
        hot,=jsonlines(log,"BENCH_HOT ")
        result,=[json.loads(s) for s in log.splitlines() if s.startswith("{") and '"first_ms"' in s]
        check(result["device"]=="metal" and result["denoiser"]=="oidn-quality-metal"
              and (result["w"],result["h"],result["spp"])==(self.w,self.h,cap)
              and result["denoise"] and hot["seed"]==seed and hot["cap"]==cap and len(means)==3,
              "wrong native film or missing pilot")
        if self.job["frames"]>1:
            check(result["frame"]==self.frame,"timeline mismatch")
        times=[result["first_ms"],*hot["ms"]]
        path=dest/f"{self.source.stem}_{cap}spp.f32"
        doc=dict(result=result,hot=hot,max_command_ms=still_parity.native_max(log),camera=rows,frame_index=self.frame,sampling=profile,
                 linear=digest(path),png=digest(path.with_suffix(".png")),
                 route=still_parity.route(log,witness))
        write(t.path/"native.json",doc)
        return path,doc["linear"],times,{"Combined":means},doc

    def pair(self,seed):
        label=self.label+f"-pair{seed}"
        with self.queue.take(label) as t:
            control,cr,cp=self.cycles(t,(seed,self.job["cycles"],0,self.job["cycles"]),False)
            native=None
            if self.instance:
                npth,sha,times,means,latency=self.instanced(t,seed,control)
            else:
                npth,sha,times,means,native=self.native(t,seed)
        if native:
            latency=native["max_command_ms"]
            status="source-only" if still_parity.stable(native) else "histogram-mismatch"
        timing_only=self.frame not in quality_frames(self.job)
        meta=dict(ticket=label,seed=seed,frame=self.frame,sha256=[sha,cr["rgb_sha256"]],
                  samples=means,cycles_sampling=control["sampling"],neo_frames=times,cycles_frames=cr["ms"],
                  neo_ms=warm(times),cycles_ms=warm(cr["ms"]),fresh=True,timing_only=timing_only)
        if timing_only:
            # Both timed renders still run with the same controls. No proxy reference,
            # unscored image comparison, or source replay on the intervening frames.
            check(native is not None and not hasattr(self,"ref"),"wrong timing-only path")
            for path,expected in ((npth,sha),(cp,cr["rgb_sha256"])):
                read(path,self.shape,expected)
            meta.update(max_command_ms=latency,still_route=native["route"],
                        stable_camera=still_parity.stable(native))
            return None,None,meta
        if native and native["route"]["loaded"]:
            # The witness has its own lease and output directory. Never time it against Cycles.
            with self.queue.take(label+"-source") as t:
                other,_,_,_,confirmation=self.native(t,seed,witness=True)
                latency=max(latency,confirmation["max_command_ms"])
                proof=None
                if still_parity.stable(native) and native["camera"]==confirmation["camera"]:
                    same=all(filecmp.cmp(npth.with_suffix(ext),other.with_suffix(ext),shallow=False)
                             for ext in (".f32",".png"))
                    if not same:
                        proof=still_parity.pixel_proof(npth,other,native,confirmation,self.shape,self.sigma)
                        write(t.path/"pixels.json",proof)
                status=still_parity.verdict(native,confirmation,proof,proof["sigma"] if proof else None)
        # Read only the last complete timed films. Do all visual conversion on a separate lease.
        neo=read(npth,self.shape,sha)
        cy=read(cp,self.shape,cr["rgb_sha256"])
        paths=[("neo-"+str(seed),npth),("cycles-"+str(seed),cp)]
        with self.queue.take(label+"-display") as t:
            self.display(t,"display",paths)
        meta["sha256"].append(self.refhash)
        meta.update(max_command_ms=latency,reference_ok=self.psnr["full"]["above_floor"])
        if native:
            meta.update(still_route=native["route"],source_verdict=status,
                        source_match=None if status=="source-only" else status=="exact")
        return neo,cy,meta
