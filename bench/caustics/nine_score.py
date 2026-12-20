"""Re-evaluate R8 stock glass and R9 variants on pinned, independent fixed references."""
import json
from pathlib import Path

from nine_run import ROOT
from r7_scene import replay_settings
from glass_round import profile, sha, read, load, row_for, key, csvfile, criteria
from round_seven import root as r7, focus_widths, TOL, prod
from run import trial_diagnostics, out


def point(control, trial, meta, edge_ok, peak):
    delta={k:round(float(trial[k])-float(control[k]),7) for k in criteria}
    missed=[k for k in criteria if float(trial[k])<float(control[k])]
    if edge_ok not in ("",18):
        missed.append("width")
    if meta["overlap"]:
        missed.append("overlap")
    ms=meta["first_ms"]
    return dict(scene=trial["scene"],tag=trial["tag"],seed=trial["seed"],cap=trial["cap"],
                mean_spp=meta["mean_spp"],first_ms=ms,trace_ms=meta["gpu_walk_ms"],ns=meta["ns_per_sample"],
                cy_ms=control["first_ms"],x=round(float(control["first_ms"])/ms,6) if not missed else "",
                **delta,miss=" ".join(missed),edge_ok=edge_ok,peak_px=peak,
                sha=trial["png_sha"],ref_sha=trial["ref_sha"],program=meta["sha256"],png=trial["png"])


def inspect():
    frozen=read(r7/"quality.csv")
    cache={key(r):r for r in read(ROOT/"quality.csv")}
    result=[]
    profiles=[]
    quality=[]
    for s in ("whisky","perfume_glass","ring","water"):
        control,=[r for r in frozen if r["scene"]==s and r["w"]=="1920" and r["role"]=="cycles"]
        ref=out/control["ref"]
        assert sha(ref)==control["ref_sha"] and sha(out/control["png"])==control["png_sha"]
        data=load(ref)
        for receipt in sorted((ROOT/"product6/1920"/s).glob("*/results.json")):
            r,=json.loads(receipt.read_text())
            f=Path(r["png"])
            assert r["device"]=="metal" and r["denoiser"]=="oidn-quality-metal" and r["denoise"]
            assert r["runs"]==1 and r["scene"]==s and r["w"]==1920 and r["h"]==1080
            assert r["flags"]["NB_BENCH_CYCLES"]==replay_settings(s,"r8")
            assert f.parent==receipt.parent and r["tag"]==f.parent.name and sha(Path(r["binary"]))==r["sha256"]
            log=trial_diagnostics(receipt.parent/"render.log")
            assert "caustic-eye:" in log and not any(k in log for k in ("InnocentVictim","GPU Hang","Metal retry","DISCARD","fallback"))
            meta=profile(r,log)
            meta["overlap"]=int("R6 CPU overlap" in log)
            assert meta["sample_count"]>0 and meta["gpu_walk_ms"]>0 and meta["gpu_walk_ms"]<meta["first_ms"]
            profiles.append(meta)
            entry=("trial",f,r["seed"],r["spp"],r["first_ms"],r["tag"])
            q=row_for(s,1920,entry,data,ref,control["ref_sha"],cache)
            quality.append(q)
            edge_ok=peak=""
            if s=="water":
                a=focus_widths(load(prod/"1920/water/cycles/probmean.png"))
                b=focus_widths(load(f)[810:,1215:1305])
                ds=[abs(a[k]["edge10_90"]-b[k]["edge10_90"]) for k in a]
                edge_ok=sum(v<=TOL for v in ds)
                peak=round(max(ds),6)
            result.append(point(control,q,meta,edge_ok,peak))
    csvfile(ROOT/"profile.csv",profiles)
    csvfile(ROOT/"quality.csv",quality)
    csvfile(ROOT/"compare.csv",result)
    for r in result:
        print(r["scene"],r["tag"].replace("studio.t.",""),r["first_ms"],r["ns"],r["x"] or "-",
              *(r[k] for k in criteria),r["miss"])


if __name__=="__main__":
    inspect()
