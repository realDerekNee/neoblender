"""Check recorded R8 inputs without modifying the source, images or branch."""
import csv
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import numpy as np

from prepare import ROOT, WORK, sha

prior=ROOT/"target/r8"
module=Path(sys.argv[1]).resolve()
candidate=Path(sys.argv[2]).resolve()
sys.path[:0]=[str(module/"bench/material_nodes"),str(module/"bench/production")]
import render
from gates import assess
from node_graph import Compiler


def write(path,rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def diff(old, new):
    a,b=[np.fromfile(p,"<f4",offset=8).astype(float) for p in (old,new)]
    assert a.shape == b.shape and np.all(np.isfinite(b))
    return dict(before=sha(old),after=sha(new),max_abs=float(np.max(np.abs(a-b))),
                nrmse_pct_vs_r8=100*np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-20))


def load(src, out, nodes=False):
    out.mkdir()
    for f in src.iterdir():
        if f.suffix in (".bin",".rgba",".gz",".hdr",".dat",".tga",".npy") or f.name=="reference.json" or (
                f.name.startswith("map") and f.suffix==".png" and not nodes):
            (out/f.name).symlink_to(f)
    spec=json.loads((src/"scene.json").read_text())
    if nodes:
        # Apply the new terminal compiler pass to the archived Blender output.
        for m in spec["materials"].values():
            g=m.get("node_graph")
            if not g or not any(v[0]=="wave" for v in g["ops"]):
                continue
            c=Compiler(None,{})
            c.ops,c.leaves=g["ops"],g["leaves"]
            assert c.ops[:2]==[["constant",0,[],[[v]*4]] for v in (0,1)]
            c.stabilize_wave_phases()
            g.update(ops=c.ops,leaves=c.leaves)
    (out/"scene.json").write_text(json.dumps(spec))
    return spec


def nodes():
    render.BINARY=candidate
    rows=[]
    for folder in ("cases","expanded"):
        for path in sorted((prior/"lastinput"/folder).glob("*/scene.json")):
            d=path.parent
            with tempfile.TemporaryDirectory(dir=WORK) as tmp:
                out=Path(tmp)/d.name
                load(d,out,True)
                render.render(out,leased=True)
                images,_=render.score(out)
                result=diff(d/"verified-neo-0.aov",out/"neo-0.aov")
                rows.append(dict(case=d.name,**assess(*images),**result))
    write(WORK/"nodes.csv",rows)
    print(len(rows),sum(r["passed"] for r in rows),max(r["max_abs"] for r in rows))
    assert len(rows)==89 and all(r["passed"] for r in rows)


def rebuild(name, out, src):
    """Restore missing shared assets from source, always inside this job's scratch."""
    import time
    import shutil
    from PIL import Image
    revision="28acfae7" if name=="monster" else "558a28de"
    production=WORK/("prod-"+revision)/"bench/production"
    sys.modules.pop("height_fields",None)
    sys.path.insert(0,str(production))
    from height_fields import finish
    files={"classroom":"classroom/classroom.blend","flat":"flat-archiviz.blend",
           "monster":"monster_under_the_bed_sss_demo_by_metin_seven.blend"}
    blend=ROOT.parent/"neoblender-production/target/scenes"/files[name]
    assert shutil.disk_usage(WORK).free>2_000_000_000
    out.mkdir()
    job=dict(out=str(out),height=1080,name=name,profile="scene",tag="capture_scene")
    cmd=["nice","-n","12","/Applications/Blender.app/Contents/MacOS/Blender","-b","--factory-startup",
         "-Y","--disable-depsgraph-on-file-load","-t","5",str(blend),"--python-exit-code","2",
         "-P",str(production/"capture.py"),"--",json.dumps(job)]
    print("capture",name,flush=True)
    completed=sp.run(cmd,env=dict(os.environ,NB_BENCH_LAUNCH_NS=str(time.time_ns())),
                     stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
    if completed.returncode:
        raise RuntimeError(completed.stdout[-1500:])
    result,=[json.loads(s[7:]) for s in completed.stdout.splitlines() if s.startswith("RESULT ")]
    count,side=result["tiles"],result["atlas_side"]
    for i in range((count+side*side-1)//(side*side)):
        with Image.open(out/f"tiles{i}.tga") as im:
            assert im.width==im.height==side*384
            for k in range(min(side*side,count-i*side*side)):
                x,y=k%side*384,(side-1-k//side)*384
                im.crop((x,y,x+384,y+384)).save(out/f"map{i*side*side+k}.png",compress_level=1)
    restored=json.loads((out/"scene.json").read_text())
    finish(out,restored["materials"])
    original=json.loads((src/"scene.json").read_text())
    differences=[k for k in original if original[k]!=restored.get(k)]
    print("snapshot",name,"different keys",differences,"triangles",restored["triangles"],flush=True)
    snapshot={"classroom":"vent24","monster":"sphere25","flat":"uv24"}[name]
    root=ROOT.parent/"neoblender-production/target/production"/name
    capture=json.loads((root/snapshot/"capture_scene.json").read_text())
    manifest=json.loads((root/(".capture-"+capture["cache_key"]+".json")).read_text())
    hashes={k:sha(out/k)==v for k,v in manifest["assets"].items()
            if k.endswith((".bin",".hdr",".png",".dat",".rgba"))}
    print("inputs",len(hashes),[k for k,v in hashes.items() if not v][:10],
          restored["tiles"],original["tiles"],flush=True)
    (WORK/(name+"-assets.json")).write_text(json.dumps(dict(snapshot=snapshot,revision=revision,
        key=capture["cache_key"],blend=sha(blend),matched=hashes),indent=2)+"\n")
    assert all(restored[k]==original[k] for k in ("triangles","tiles","blocks"))
    assert list(restored["materials"])==list(original["materials"])
    (out/"scene.json").write_text(json.dumps(original))
    return original


def scenes():
    path=WORK/"repeat.csv"
    rows=list(csv.DictReader(path.open())) if path.exists() else []
    for name in ("d110","cloth26","monster","classroom","flat"):
        if sys.argv[4:] and name not in sys.argv[4:]:
            continue
        if any(r["scene"]==name for r in rows):
            continue
        hero=name=="d110"
        src=prior/"neo64/actual-rr-hair" if hero else prior/"real"/name
        binary=candidate if hero else prior/"still4"
        tag="h512" if hero else "still4"
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            out=Path(tmp)/name
            if name in ("classroom","monster","flat") and not (src/"geometry.bin").exists():
                spec=rebuild(name,out,src)
            else:
                spec=load(src,out)
            job=dict(out=str(out),height=spec["height"],ref=True,probe=True,runs=2,
                     spp=512 if hero else 8 if name=="cloth26" else 96,
                     seed=117 if hero else 42,tag="repeat")
            env=dict(os.environ,NB_DUMP_AOV=str(out/"probe"),NB_RENDER_CORE="1",NB_ADAPTIVE="0")
            if hero:
                env.update(NB_DEBUG="1",NB_STILL_GLOBAL_LIGHTS="0",NB_R8_PASS="0")
            else:
                job.update(profile="scene",name="cloth" if name=="cloth26" else name)
            p=sp.run(["nice","-n","12",binary,json.dumps(job)],env=env,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
            text=p.stdout
            if p.returncode:
                raise RuntimeError(text[-1200:])
            result,=[json.loads(s[7:]) for s in text.splitlines() if s.startswith("RESULT ")]
            assert result["device"]=="metal" and result["denoiser"]=="none" and "Metal retry" not in text
            for i,seed in enumerate(result["seeds"]):
                change=diff(src/f"{tag}-{i}.aov",out/f"repeat-{i}.aov")
                rows.append(dict(scene=name,binary=sha(binary),seed=seed,spp=job["spp"],**change))
                print(name,seed,change["max_abs"],change["nrmse_pct_vs_r8"],flush=True)
            # Use the same fresh geometry for both material binaries if an
            # earlier cache or device run differs, and score the original RGB.
            if hero:
                job.update(tag="prior")
                q=sp.run(["nice","-n","12",prior/"verified",json.dumps(job)],env=env,
                         stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
                if q.returncode: raise RuntimeError(q.stdout[-1200:])
                refs=[np.fromfile(prior/f"ref512/base/{s}.exr.Combined.f32","<f4").reshape(128,228,3).astype(float) for s in (42,83)]
                for i in range(2):
                    r=rows[i-2]
                    r.update({"paired_"+k:v for k,v in diff(out/f"prior-{i}.aov",out/f"repeat-{i}.aov").items()})
                results=[]
                for variant in ("prior","repeat"):
                    for i in range(2):
                        x=np.fromfile(out/f"{variant}-{i}.aov","<f4",offset=8,count=128*228*3).reshape(128,228,3).astype(float)
                        results.append(dict(variant=variant,seed=result["seeds"][i],**assess(*refs,x)))
                write(WORK/"paired-d110.csv",results)
                print("d110",[(r["variant"],r["energy_pct"],r["worst_tile_channel_pct"],r["passed"]) for r in results])
            elif name!="cloth26":
                from PIL import Image
                w,h=spec["width"],spec["height"]
                def beauty(p):
                    x,y=map(int,np.fromfile(p,"<u4",count=2))
                    rgb=np.fromfile(p,"<f4",offset=8,count=x*y*3).reshape(y,x,3)
                    if (x,y)==(w,h):
                        return rgb.astype(float)
                    return np.stack([np.asarray(Image.fromarray(z).resize((w,h),Image.Resampling.BOX))
                                     for z in rgb.transpose(2,0,1)],axis=2).astype(float)
                ref=beauty(ROOT.parent/"neoblender-production/target/production"/name/"init21/cycles_probe512-0.aov")
                scores=[]
                for variant in ("still4","repeat"):
                    p=src if variant=="still4" else out
                    x=(beauty(p/(variant+"-0.aov"))+beauty(p/(variant+"-1.aov")))/2
                    scores.append(dict(scene=name,version=variant,cycles=ref.mean(),metal=x.mean(),
                                  energy_pct=100*(x.mean()/ref.mean()-1),
                                  nrmse_pct=100*np.linalg.norm(x-ref)/np.linalg.norm(ref)))
                write(WORK/(name+"-metrics.csv"),scores)
                print("energy",name,[v["energy_pct"] for v in scores],flush=True)
        for row in rows:
            for key in ("before","after","max_abs","nrmse_pct_vs_r8"):
                row.setdefault("paired_"+key,"")
        write(path,rows)
    assert sys.argv[4:] or len(rows)==10


if __name__=="__main__":
    assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text())==os.getppid()
    (nodes if sys.argv[3]=="nodes" else scenes)()
