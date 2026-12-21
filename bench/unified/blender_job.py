"""Blender 5.3 background jobs. All invocations are children of a Studio lease."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(job):
    import bpy
    if "blend" in job:
        require(bpy.ops.wm.open_mainfile(filepath=job["blend"], load_ui=False, use_scripts=False)
                == {"FINISHED"} and not bpy.app.autoexec_fail, "project load")
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from neoblender_bridge.compiler import compile_scene
        os.environ["NB_VOLUME_CACHE"] = str(Path(job["scratch"]) / "vdb")
        ir = json.loads(Path(job["ir"]).read_text())
        compile_scene(ir)
        if job.get("volume"):
            # Identical to the native zero-radius spot in the volume IR reference.
            for lamp in bpy.data.lights:
                if lamp.type == "SPOT":
                    lamp.shadow_soft_size = 0
    sc = bpy.context.scene
    if job["frames"] > 1:
        require((sc.frame_start,sc.frame_end,sc.render.fps/sc.render.fps_base)==(0,180,30),
                "timeline drift")
        sc.frame_set(job["frame"])
    w,h = job["size"]
    r = sc.render
    r.resolution_x,r.resolution_y,r.resolution_percentage = w,h,100
    r.dither_intensity = 0
    require(not r.use_border and sc.camera is not None,"unknown camera or region")
    return sc


def view(sc):
    v = sc.view_settings
    return dict(frame=sc.frame_current, camera=sc.camera.name, view=v.view_transform,
                look=v.look, exposure=v.exposure, gamma=v.gamma)


def display(job, sc):
    import bpy
    require(view(sc)==job["view"],"view transform or frame changed")
    w,h = job["size"]
    fmt = sc.render.image_settings
    fmt.file_format,fmt.color_mode,fmt.color_depth = "PNG","RGB","8"
    image = bpy.data.images.new("Measured film",width=w,height=h,alpha=True,float_buffer=True)
    image.alpha_mode = "PREMUL"
    buf = np.ones((h,w,4),np.float32)
    for src,expected,dst in job["images"]:
        arr = np.fromfile(src,dtype="<f4").reshape(h,w,3)
        require(hashlib.sha256(arr).hexdigest()==expected and np.isfinite(arr).all(), "wrong source RGB")
        buf[:,:,:3] = arr[::-1]
        image.pixels.foreach_set(buf.ravel())
        image.update()
        image.save_render(dst,scene=sc)
    return dict(view=view(sc),count=len(job["images"]))


def native(job, sc):
    import bpy
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type=="METAL"
    prefs.metalrt="ON"
    r = sc.render
    r.engine = "CYCLES"
    r.use_persistent_data=True
    c = sc.cycles
    c.device="GPU"
    is_ref = job["reference"]
    seed,n,offset,count = job["range"]
    c.samples,c.seed,c.use_animated_seed,c.time_limit = n,seed,False,0
    c.use_adaptive_sampling = not is_ref and job["threshold"]>0
    if c.use_adaptive_sampling:
        c.adaptive_threshold=job["threshold"]
    c.use_denoising=not is_ref and job["denoise"]
    if c.use_denoising:
        c.denoiser="OPENIMAGEDENOISE"
        c.denoising_prefilter="ACCURATE"
        if hasattr(c,"denoising_use_gpu"):
            c.denoising_use_gpu=True
    c.use_sample_subset = count!=n
    if c.use_sample_subset:
        c.sample_offset,c.sample_subset_length = offset,count
    require(is_ref or (n==job["cycles"] and offset==0 and count==n),"partial timed frame")
    fmt = r.image_settings
    fmt.file_format,fmt.color_mode,fmt.color_depth,fmt.exr_codec = "OPEN_EXR","RGB","32","NONE"

    def settings():
        devices=[d.name for d in prefs.devices if d.use]
        require(devices and all(d.type=="METAL" for d in prefs.devices if d.use) and
                c.device=="GPU" and prefs.metalrt=="ON" and r.engine=="CYCLES","GPU required")
        saved={k:getattr(c,k) for k in job["saved"]}
        require(saved==job["saved"],"Cycles source mismatch "+repr(saved))
        require((c.samples,c.seed,c.use_animated_seed,c.time_limit)==(n,seed,False,0) and
                c.use_sample_subset==(count!=n) and (count==n or
                (c.sample_offset,c.sample_subset_length)==(offset,count)),"sample range mismatch")
        require(c.use_adaptive_sampling==(not is_ref and job["threshold"]>0) and
                (not c.use_adaptive_sampling or abs(c.adaptive_threshold-job["threshold"])<1.e-6)
                and c.use_denoising==(not is_ref and job["denoise"]), "changed sampling")
        return dict(saved=saved,view=view(sc),devices=devices,rt=prefs.metalrt,backend=c.device,
                    persistent=r.use_persistent_data,res=[r.resolution_x,r.resolution_y])
    transport = settings()
    times = []
    for _ in range(job["runs"]):
        t=time.perf_counter_ns()
        done=bpy.ops.render.render(write_still=False)
        times.append((time.perf_counter_ns()-t)*1.e-6)
        require(done=={"FINISHED"} and settings()==transport,"incomplete render or settings drift")
    dst=Path(job["dest"])
    path = str(dst.with_suffix(".exr"))
    bpy.data.images["Render Result"].save_render(path,scene=sc)
    im=bpy.data.images.load(path, check_existing=False)
    w,h=job["size"]
    rgba=np.empty((h,w,4),np.float32)
    im.pixels.foreach_get(rgba.ravel())
    rgb=np.ascontiguousarray(rgba[::-1,:,:3],dtype="<f4")
    require(np.isfinite(rgb).all() and rgb.max()>0,"invalid film")
    rgb.tofile(dst)
    Path(path).unlink()
    return dict(transport=transport, ms=times, rgb_sha256=hashlib.sha256(rgb).hexdigest(),
                sample_range=[seed,n,offset,count],denoised=c.use_denoising,adaptive=c.use_adaptive_sampling,
                threshold=c.adaptive_threshold if c.use_adaptive_sampling else None)


if __name__=="__main__":
    import bpy
    job=json.loads(sys.argv[-1])
    require(bpy.app.version_string=="5.3.0" and bpy.app.build_hash.decode()=="02f0899d78e3","Blender build")
    if job["task"]=="stamp":
        print("UNIFIED_BLENDER",bpy.app.version_string,bpy.app.build_hash.decode(),flush=True)
    elif job["task"]=="display":
        print("RESULT",json.dumps(display(job,load(job))),flush=True)
    elif job["task"]=="cycles":
        print("RESULT",json.dumps(native(job,load(job))),flush=True)
    else:
        raise ValueError("unknown task")
