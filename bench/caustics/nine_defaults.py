"""Interleaved stock/default controls. No glass flags and no camera tuning."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import run
from glass_round import sha, csvfile, load
from glass_seven import guarded_entry
import glass_six
from nine_run import ROOT

controls = ROOT/"controls"
studio = run.out.parent/"round1/scenes"
snapshot = Path("../nb-integrated-r4/.integrate/r7-scene11").resolve()
cases = {
    "phone": (studio/"phone_dark.nb",64),
    "speaker": (studio/"speaker_light.nb",64),
    "classroom": (snapshot/"classroom",32),
    "monster": (snapshot/"monster",32),
}


def measure(name,build,mode,repeat):
    if (name,build,mode)==("phone","r8scene","core"):
        raise ValueError("Retired R8 explicit-core phone control, see GLASS-HANG.md")
    src,spp = cases[name]
    exe = run.work/build/"nine_defaults"
    assert exe.is_file() and src.exists() and mode in ("default","core")
    folder = controls/name/mode/f"{repeat}-{build}"
    folder.mkdir(parents=True,exist_ok=True)
    receipt = folder/"results.json"
    log = folder/"render.log"
    if receipt.exists():
        prev=json.loads(receipt.read_text())
        assert sha(exe)==prev["binary_sha"] and sha(folder/"frame.png")==prev["sha"]
        return
    opts={"NB_DEBUG":1}
    if mode=="core":
        opts["NB_RENDER_CORE"]=1
    print(name,mode,build,repeat,time.strftime("%T"),flush=True)
    cmd=[exe,name,src,folder/"frame.png",spp,3]
    with patch.object(run.quiet,"ALLOWED",run.quiet.ALLOWED|{"nine_defaults"}):
        lines=guarded_entry(run.guarded)(log,cmd,**opts)
    row,=[json.loads(s) for s in lines if s.startswith("{")]
    diag=run.trial_diagnostics(log)
    assert not any(s in diag for s in ("caustic-eye:","GPU Hang","InnocentVictim","Metal retry","DISCARD","R6 CPU overlap"))
    assert row["name"]==name and row["core"]==(mode=="core") and row["spp"]==spp
    assert row["seed"]==42 and row["h"]==1080 and row["w"]==(1080 if name=="monster" else 1920)
    assert len(row["ms"])==3 and min(row["ms"])>0
    frame=folder/"frame.png"
    row.update(sha=sha(frame),binary_sha=sha(exe),build=build,mode=mode,
               input_sha=sha(src/"scene.json" if src.is_dir() else src),
               geom_sha=sha(src/"geometry.bin") if src.is_dir() else "",
               runs=3,repeat=repeat)
    receipt.write_text(json.dumps(row,indent=2))
    print("first/warm",round(row["ms"][0],2),round(np.mean(row["ms"][1:]),2),flush=True)


def batch(build,repeats,held=False,modes=("default",)):
    assert build.startswith("r9") and build.isalnum()
    print("worker",os.getpid(),time.strftime("%FT%T"),flush=True)
    clean = {k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_","BENCH_"))}
    limits=nullcontext() if held else glass_six.idle_filter()
    with patch.dict(os.environ,clean,clear=True),run.serial_worker() as worker,limits:
        for rep in range(repeats):
            for i,name in enumerate(cases):
                for mode in modes:
                    if (name,mode)==("phone","core"):
                        print("retired explicit-core phone pair",flush=True)
                        continue
                    j=("default","core").index(mode)
                    seq=["r8scene",build]
                    if (rep+i+j)%2: seq.reverse()
                    for b in seq:
                        try:
                            measure(name,b,mode,rep)
                        except RuntimeError as e:
                            worker.release()
                            print("dropped",name,mode,b,repr(e),flush=True)
                            if "contention" in str(e):
                                raise
                            log=controls/name/mode/f"{rep}-{b}"/"render.log"
                            if log.with_suffix(".log.retired").exists():
                                raise
                            break
    print("done",time.strftime("%FT%T"),flush=True)


def check(build,repeats,modes=("default",)):
    rows=[]
    for name in cases:
        for mode in modes:
            for i in range(repeats):
                files=[controls/name/mode/f"{i}-{b}"/"results.json" for b in ("r8scene",build)]
                if not all(p.is_file() for p in files):
                    continue
                a,b=(json.loads(p.read_text()) for p in files)
                assert all(a[k]==b[k] for k in ("name","core","input_sha","geom_sha","spp","w","h","seed","cycles"))
                for r in (a,b):
                    assert r["sha"]==sha(Path(r["output"]))
                diff=np.abs(load(a["output"])-load(b["output"]))
                rmse=float(np.sqrt(np.mean(np.square(diff,dtype=np.float64))))
                cold,hot=[float(x["ms"][0]) for x in (a,b)],[float(np.mean(x["ms"][1:])) for x in (a,b)]
                rows.append(dict(scene=name,mode=mode,rep=i,spp=a["spp"],w=a["w"],h=a["h"],
                                 base_first=cold[0],new_first=cold[1],base_warm=hot[0],new_warm=hot[1],
                                 first_pct=round(100*(cold[1]/cold[0]-1),3),warm_pct=round(100*(hot[1]/hot[0]-1),3),
                                 diff_pixels=int(np.any(diff,axis=2).sum()),peak=int(round(float(diff.max())*255)),
                                 rmse_u8=round(rmse*255,6),pair_psnr=round(float(-20*np.log10(rmse)),3) if rmse else "inf",
                                 r8_sha=a["sha"],r9_sha=b["sha"],input_sha=a["input_sha"],geom_sha=a["geom_sha"]))
    csvfile(ROOT/"controls.csv",rows)
    for r in rows:
        print(r["scene"],r["mode"],r["rep"],r["first_pct"],r["warm_pct"],r["diff_pixels"])
    if len(rows)!=len(cases)*len(modes)*repeats:
        raise RuntimeError("Incomplete controls")


if __name__=="__main__":
    {"batch":batch,"check":check}[sys.argv[1]](sys.argv[2],int(sys.argv[3]))
