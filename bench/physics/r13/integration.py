"""Production-only paths that a frozen linear probe or a pre-exported node input cannot exercise."""
import json
from pathlib import Path
import resource
import struct
import sys
import tempfile

import numpy as np
from PIL import Image

from lineage import D, F, H, HERE, git, rev, sha
from chunks import sample
sys.path.insert(0,str(HERE.parent/"r12"))
from capture_probes import FACTORY, launch
from freeze import Run, lease, dump, footprint, STAGE
from normal import probe
import surface_probes
from compare import read

SAFE="02a2322edca814db2dafd575682478d4c989eee7"
WORK=STAGE/H[:12]
CAP=WORK/"exports"
R12=HERE.parent/"r12"
SEQUENCE=json.loads((D/"source.json").read_text())["steps"]
REFS={"freeze":F,"five":SEQUENCE[5]["commit"],"film":SEQUENCE[6]["commit"],"next":H,"guard":SAFE}


def exports():
    assert rev(SAFE+"^1")==H and git("diff","--name-only",H,SAFE).decode().split()==[
        "crates/neoblender-render/examples/production.rs"]
    receipt={}
    for which,commit in REFS.items():
        path=CAP/which
        keys=[p for p in git("ls-tree","-r","--name-only",commit,"--","bench/production").decode().splitlines()
              if p.endswith(".py")]+["interop/web/portal.py"]
        files={}
        for name in keys:
            val=git("show",commit+":"+name)
            file=path/name
            file.parent.mkdir(exist_ok=True,parents=True)
            if not file.exists(): file.write_bytes(val)
            assert file.read_bytes()==val
            files[name]=sha(val)
        receipt[which]=dict(commit=commit,source=rev(commit+":bench/production"),files=files)
    assert receipt["next"]["files"]==receipt["guard"]["files"]
    dump(D/"exports.json",receipt)
    print("captured",len(receipt),"production source snapshots")


def program(which):
    x=Run(REFS[which])
    x.valid()
    return x.audit/"production"


def film():
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        tmp=Path(tmp)
        launch(FACTORY+["-P",R12/"cube.py","--",tmp],tmp)
        control=json.loads((tmp/"reference.json").read_text())
        assert control["device"]=="CPU" and all(r["maximum_error"]==0 for r in control["results"])
        test={"cycles":control,"stages":{}}
        scene=tmp/"film.blend"
        for which in REFS:
            root=CAP/which
            out=tmp/which
            out.mkdir()
            opts=dict(out=str(out),height=64)
            launch(FACTORY+[scene,"-P",root/"bench/production/capture.py","--",json.dumps(opts)],root)
            file=out/"scene.json"
            spec=json.loads(file.read_text())
            expected=which not in ("freeze","five")
            x=test["stages"][which]=dict(commit=REFS[which],film=spec.get("film_exposure"),
                 view=spec["exposure"],triangles=spec["triangles"],samples=[])
            assert x["film"]==(5 if expected else None) and x["view"]==0 and x["triangles"]==12
            if which=="five": continue
            exe=program(which)
            x["binary"]=sha(exe.read_bytes())
            for gain in [None,1,5,.25,0]:
                v=dict(spec)
                v.pop("film_exposure",None)
                if gain is not None: v["film_exposure"]=gain
                dump(file,v)
                job=dict(opts,name="cube",runs=1,spp=8,probe=True,seed=42,tag="film",ref=True,profile="scene")
                logs=launch([exe,json.dumps(job)],out,NB_RENDER_CORE="1",NB_DUMP_AOV=str(out/"probe"),
                            NB_ADAPTIVE="0",NB_BENCH_STOP_ON_RESET="1")
                rec,=[json.loads(l[7:]) for l in logs.splitlines() if l.startswith("RESULT ")]
                assert rec["device"]=="metal" and rec["seeds"]==[42]
                with (out/"film-0.aov").open("rb") as f:
                    assert struct.unpack("<II",f.read(8))==(64,64)
                    aov=np.fromfile(f,"<f4").reshape(3,64,64,3)
                assert np.isfinite(aov).all()
                if gain is None:
                    base=aov.copy()
                    assert base[0].mean()>0
                factor=gain if expected and gain is not None else 1
                assert np.array_equal(aov[0],base[0]*factor) and np.array_equal(aov[1:],base[1:])
                x["samples"].append(dict(input=gain,mean=float(aov[0].mean(dtype="d")),
                       rgb=sha(aov[0].tobytes()),other=sha(aov[1:].tobytes())))
            print("film",which,x["film"],[r["mean"] for r in x["samples"]],flush=True)
            dump(D/"film.json",test)
        assert test["stages"]["film"]["samples"]==test["stages"]["next"]["samples"]==test["stages"]["guard"]["samples"]


def chart():
    signal=np.array([[18,45,217],[232,180,24]],dtype="u1")
    img=signal[np.indices((768,768))[1]%2]
    data={}
    for which in REFS:
        root=CAP/which
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            folder=Path(tmp)
            Image.fromarray(img).save(folder/"pattern.png")
            launch(FACTORY+["-P",R12/"chart.py","--",json.dumps({"out":tmp,"height":64})],root)
            rec=data[which]=json.loads((folder/"chart.json").read_text())
            atlas=np.asarray(Image.open(folder/"tiles0.tga").convert("RGB"))
            assert rec["side"]==4 and atlas.shape==(1536,1536,3)
            def tile(i):
                return atlas[(3-i//4)*384:(4-i//4)*384,i%4*384:(i%4+1)*384]
            rec["sockets"]=[tile(i)[192,192].tolist() for i in range(8)]
            src=np.load(folder/"native8.npy",allow_pickle=False) if rec["base_native"] else tile(8)
            if which!="freeze": assert np.array_equal(src,img)
            rec.update(stored=list(src.shape[:2]),red_range=[int(src[:,:,0].min()),int(src[:,:,0].max())],
                       pixel_hash=sha(src.tobytes()))
            print(which,"sockets",rec["sockets"][:2],rec["red_range"],flush=True)
            dump(D/"chart.json",data)
    ref=json.loads((R12/"measurements/chart.json").read_text())
    assert data["freeze"]==ref["stock"] and data["five"]==data["film"]==ref["next"]
    assert data["next"]==data["guard"] and data["next"]["sockets"]==ref["sockets"]["sockets"]


def chunks():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    rows=[]
    for which in ("freeze","film","next","guard"):
        exe=program(which)
        for gain in [1,5,0]:
            negative=which in ("film","next") and gain==0
            v=sample(exe,gain,negative=negative,stock=which=="freeze")
            row=dict(stage=which,commit=REFS[which],gain=gain,binary=sha(exe.read_bytes()),
                     seeds=[42,43],spp=8,exit=int(v) if negative else 0,
                     failure="duplicate linear sample chunk" if negative else "",
                     peak=None if negative else int(v.max()),rgb=None if negative else sha(v.tobytes()))
            rows.append(row)
            print("chunks",which,gain,row["exit"],row["peak"],flush=True)
            dump(D/"chunks.json",rows)
    assert rows[-1]["peak"]==0 and len({r["rgb"] for r in rows[:3]})==1
    for gain in [1,5]:
        assert len({r["rgb"] for r in rows[3:] if r["gain"]==gain})==1


def surfaces():
    surface_probes.INPUT=CAP
    surface_probes.WORK=WORK
    exe=program("next")
    shapes=surface_probes.shapes(exe)
    dump(D/"lamps.json",shapes)
    assert shapes["normal_test_status"]==shapes["lamp_test_status"]==0
    probe(exe,D,H)
    assert all(json.loads((D/"boundary.json").read_text())["tests"].values())
    prior=read(R12/"measurements/r11-boundary.csv")
    assert [(r["spec_sha"],r["digest"]) for r in read(D/"boundary.csv")]==[(r["spec_sha"],r["digest"]) for r in prior]
    rows={x:surface_probes.nested_blue(x) for x in ("freeze","five","film","next","guard")}
    dump(D/"blue.json",rows)
    assert rows["freeze"]["slope_rms"]>.02 and rows["next"]["slope_rms"]<1.e-12
    assert rows["five"]==rows["film"]==rows["next"]==rows["guard"]


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    if sys.argv[1:]==["stage"]:
        exports()
    else:
        lease()
        footprint()
        for action in sys.argv[1:] or ("chart","surfaces","film","chunks"):
            {"film":film,"chunks":chunks,"chart":chart,"surfaces":surfaces}[action]()
            lease()
        footprint()
