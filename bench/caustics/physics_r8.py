"""Read R8 RNA again, check both native profiles, replay the same R7 camera films."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import glass
import physics_r5 as p
import physics_r6 as audit
import run
from glass_seven import guarded_entry
from score import csvfile, load, db

REV = "df2ab17447e876e8cbb9827144c95fe9bb5e7220"
SUITE = "7dedd70a57a8295872cbf741f9ca73fc87abd803"
dest = p.GLASS / "r8"
before = p.GLASS / "r7"
stage = p.REPO / "target/caustics-r8"
bridge = p.REPO / "neoblender_bridge/cycles_settings.py"
build = run.work/"r8scene"
inputs = [
    ("water",1920,"cascade.d.n1440.s6.k131072.l.j.cic",640,6),
    ("perfume_glass",1920,"studio.t.p.l.j.y.c.a2.cross.cond.thin.h",672,7),
    ("ring",1920,"studio.t.l.j.x.c.thin.a2.plane",1536,9),
    ("whisky",1920,"studio.t.l.j.z.c.cross.thin",512,10),
    ("perfume_glass",1920,"studio.t.p.l.j.y.c.a2.cross.cond.thin.h",720,6),
    ("whisky",1920,"studio.t.l.j.z.c.cross.thin.cond",768,9),
    ("whisky",1920,"studio.t.l.j.z.c.cross.thin.cond",640,9),
    ("whisky",1920,"studio.t.l.j.z.c.cross.thin.cond",896,8),
    ("ring",1920,"studio.t.l.j.x.c.thin.a2.plane.avg4",1536,7),
    ("water",640,"cascade.d.n1152.s3.k131072.l.j",3072,5),
    ("perfume_glass",640,"studio.t.p.l.j.y.c.ord8",2048,3),
    ("ring",640,"studio.t.l.j.a1",3072,9),
    ("whisky",640,"studio.t.l.j.q.c.a2.ord8",2560,10),
]


def configure():
    audit.SUITE, audit.REV = SUITE, REV
    audit.STAGE = stage / "audit"
    audit.AUDIT = audit.STAGE / "bench/physics"
    audit.BIN = audit.STAGE / ".audit"
    audit.DEST = dest / "audit"
    audit.ADAPTER = "native-r7"  # R8 preserves the native per-scene probe ABI.


def prepare():
    folder = dest/"transport"
    folder.mkdir(parents=True,exist_ok=True)
    for name in run.scenes:
        blend = (run.studio/"blend" if name=="perfume_glass" else run.work)/(name+".blend")
        previous = p.read(before/"transport"/(name+".json"))
        assert p.sha(blend)==previous["blend_sha"]
        raw = folder/(name+".rna.json")
        cmd = [run.blender,"-b","--factory-startup","--disable-autoexec",blend,"--python-exit-code","1",
               "--python",bridge,"--",raw]
        with (folder/(name+".log")).open("w") as log:
            subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=60)
        source = p.read(raw)["cycles"]
        assert set(source)==set(previous["source"])|{"use_light_tree"}
        assert all(source[k]==v for k,v in previous["source"].items())
        current = dict(previous["replay"], use_light_tree=source["use_light_tree"])
        p.put(folder/(name+".json"),dict(source=source,replay=current,blend_sha=p.sha(blend),bridge_sha=p.sha(bridge)))
        print(name,"use_light_tree",source["use_light_tree"],flush=True)
    # Preserve untimed CPU evidence in the report as well as the build tree.
    for name in ("white","r8","glass","py"):
        log = stage / (name+".log")
        if log.exists():
            shutil.copyfile(log,dest/(name+".log"))
    audit.prepare()


def prior(name,w,method,cap,threshold):
    tag=f"{method}-r7scene-{cap}-{threshold}-42-1"
    return before/"product6"/str(w)/name/tag/"results.json"


def run_qa():
    # The inputs and samples are frozen. Do not use these timings for
    # ranking. The same real FIFO and per-child deadline apply.
    print("worker",os.getpid(),flush=True)
    with run.serial_worker() as worker:
        audit.render(worker)
        p.BIN = build
        p.SOURCES = {"replay":("gpu_bench",REV)}
        def capture(log,args,**flags):
            assert args[0]==build/"gpu_bench" and args[1]=="still"
            assert flags["NB_RENDER_CORE"]==1 and flags["NB_WAVEFRONT"]==1
            assert not any(k.startswith("NB_PHYSICS") for k in os.environ)
            settings = {k:str(v) for k,v in flags.items()}
            log.parent.mkdir(parents=True, exist_ok=True)
            settings.update(NB_DEBUG="1", NB_CACHE_DIR=str(run.work/"cache"),
                            NEOBLENDER_DAEMON="0", NEOBLENDER_BLENDER_MODE="oneshot")
            with patch.dict(os.environ,settings):
                for key in list(os.environ):
                    if key.startswith("NB_CAUSTICS_") and key not in settings:
                        del os.environ[key]
                return p.capture(worker,log,args)
        with patch.object(run,"guarded",guarded_entry(capture)),patch.object(glass,"base",dest/"replay"):
            for name,w,method,cap,threshold in inputs:
                assert prior(name,w,method,cap,threshold).is_file()
                print("replay",name,w,cap,flush=True)
                glass.neo(name,w,method,"r8scene",str(cap),str(threshold),"42","1")


def compare():
    from round_seven import prod, focus_widths, TOL
    rows,edges=[],[]
    for name,w,method,cap,threshold in inputs:
        old=prior(name,w,method,cap,threshold)
        assert old.is_file()
        path=dest/"replay"/str(w)/name/old.parent.name.replace("-r7scene-","-r8scene-")
        a,=p.read(old)
        b,=p.read(path/"results.json")
        for r in (a,b):
            assert r["device"]=="metal" and r["denoiser"]=="oidn-quality-metal" and r["runs"]==1
            assert p.sha(Path(r["binary"]))==r["sha256"]
        assert all(a[k]==b[k] for k in ("w","h","spp","scene","seed","denoise"))
        x,y=(dict(r["flags"]) for r in (a,b))
        prev=json.loads(x.pop("NB_BENCH_CYCLES"))
        cur=json.loads(y.pop("NB_BENCH_CYCLES"))
        assert x==y and cur==p.read(dest/"transport"/(name+".json"))["replay"]
        assert prev=={k:v for k,v in cur.items() if k!="use_light_tree"}
        left,right=map(lambda r:Path(r["png"]),(a,b))
        u,v=load(left),load(right)
        assert u.shape==v.shape==(w*9//16,w,3) and np.isfinite(v).all()
        err=np.abs(u-v)
        ok=peak=""
        if name=="water" and w==1920:
            ref=focus_widths(load(prod/"1920/water/cycles/probmean.png"))
            cand=focus_widths(v[810:,1215:1305])
            ds=[cand[k]["edge10_90"]-ref[k]["edge10_90"] for k in ref]
            ok=sum(abs(d)<=TOL for d in ds)
            peak=max(map(abs,ds))
            for (x0,side),d in zip(ref,ds):
                edges.append(dict(x=x0,side=side,delta_px=d,passed=int(abs(d)<=TOL)))
        rows.append(dict(scene=name,w=w,tag=b["tag"],light_tree=cur["use_light_tree"],
                         identical=int(not err.any()),pixels_changed=int(np.count_nonzero(np.any(err,axis=2))),
                         max_code=round(float(err.max())*255,4),mean_abs_code=round(float(err.mean())*255,7),
                         psnr="" if not err.any() else db(err**2),edge_ok=ok,peak_px=peak,
                         r7_sha=p.sha(left),r8_sha=p.sha(right),binary_sha=b["sha256"]))
    assert all({r["scene"] for r in rows if r["w"]==w}==set(run.scenes) for w in (1920,640))
    csvfile(dest/"port-check.csv",rows)
    csvfile(dest/"edges.csv",edges)
    print("Identical",sum(r["identical"] for r in rows),"/",len(rows))
    # The audit suite and the local renderer each have a run.py and
    # score.py. Never share their module caches across the two scorers.
    p.put(audit.DEST/"manifest.json",[p.read(audit.DEST/"record.json")])
    result = subprocess.run([sys.executable,audit.AUDIT/"accept.py","--score","--out",audit.DEST])
    table = audit.DEST/"physics_probe/summary.csv"
    if result.returncode not in (0,1) or not table.exists():
        raise RuntimeError("No verified physical summary")
    print(table.read_text())


if __name__=="__main__":
    configure()
    {"prepare":prepare,"render":run_qa,"score":compare}[sys.argv[1]]()
