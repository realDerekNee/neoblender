"""Exercise the frozen exporter using real Blender inputs. Treat all modified variants as controls."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from freeze import D,INPUT,HERE,WORK,FROZEN,Run,lease,dump,sha,footprint

BLENDER="/Applications/Blender.app/Contents/MacOS/Blender"
FACTORY=[BLENDER,"-b","--factory-startup","-Y","-t","2","--python-exit-code","2"]


def launch(args,cwd,**flags):
    lease()
    env={k:v for k,v in os.environ.items() if not k.startswith(("NB_","HB_"))}
    env.update(flags,TMPDIR=str(WORK),NB_BENCH_LAUNCH_NS=str(time.time_ns()))
    p=sp.run(["nice","-n","12",*args],env=env,cwd=cwd,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
    if p.returncode or "Metal retry" in p.stdout:
        raise RuntimeError(p.stdout[-1700:])
    return p.stdout


def film(folder,run):
    launch(FACTORY+["-P",HERE/"cube.py","--",folder],folder)
    data=json.loads((folder/"reference.json").read_text())
    assert data["minimum"]==0 and data["device"]=="CPU"
    assert all(row["maximum_error"]==0 for row in data["results"])
    scene=folder/"film.blend"
    test=dict(commit=FROZEN,cycles=data,blend_sha256=sha(scene),binary=sha(run.audit/"production"))
    for which in ("stock","sockets"):
        root=INPUT/which
        work=folder/which
        work.mkdir()
        opts=dict(out=str(work),height=64)
        export=root/"bench/production/capture.py"
        launch(FACTORY+[scene,"-P",export,"--",json.dumps(opts)],root)
        path=work/"scene.json"
        spec=json.loads(path.read_text())
        record=test[which]=dict(actual_gain=spec.get("film_exposure"),view=spec["exposure"],
                        triangles=spec["triangles"],capture_script=sha(export))
        assert record["actual_gain"]==(None if which=="stock" else 5) and not record["view"]
        if which!="stock": continue
        rows=[]
        for gain in [None,1,5]:
            if gain is not None:
                spec["film_exposure"]=gain
                dump(path,spec)
            job=dict(opts,name="cube",runs=1,spp=8,probe=True,seed=42,tag="film",ref=True,profile="scene")
            msg=launch([run.audit/"production",json.dumps(job)],work,NB_RENDER_CORE="1",
                NB_DUMP_AOV=str(work/"probe"),NB_ADAPTIVE="0",NB_BENCH_STOP_ON_RESET="1")
            meta,=[json.loads(s[7:]) for s in msg.splitlines() if s.startswith("RESULT ")]
            assert meta["device"]=="metal" and meta["seeds"]==[42]
            with (work/"film-0.aov").open("rb") as f:
                assert struct.unpack("<II",f.read(8))==(64,64)
                rgb=np.fromfile(f,"<f4").reshape(3,64,64,3)[0]
            assert np.isfinite(rgb).all() and rgb.mean()>0
            rows.append(dict(input=gain,mean=float(rgb.mean(dtype="d")),digest=hashlib.sha256(rgb.tobytes()).hexdigest()))
        assert len({x["digest"] for x in rows})==1
        record["frozen_production"]=rows
    dump(D/"film.json",test)
    print("film",test["stock"],flush=True)


def charts(folder):
    signal=np.array([[18,45,217],[232,180,24]],dtype="u1")
    img=signal[np.indices((768,768))[1]%2]
    data={}
    for which in ("stock","sockets","next"):
        root=INPUT/which
        work=folder/which
        work.mkdir()
        Image.fromarray(img).save(work/"pattern.png")
        opts=dict(out=str(work),height=64)
        launch(FACTORY+["-P",HERE/"chart.py","--",json.dumps(opts)],root)
        record=data[which]=json.loads((work/"chart.json").read_text())
        atlas=np.asarray(Image.open(work/"tiles0.tga").convert("RGB"))
        side=record["side"]
        size=atlas.shape[0]//side
        assert size==384 and list(record["source"])==[768,768] and side==4
        def tile(i):
            row=side-i//side-1
            return atlas[row*size:(row+1)*size,i%side*size:(i%side+1)*size]
        record["sockets"]=[tile(i)[size//2,size//2].tolist() for i in range(8)]
        if record["base_native"]:
            decoded=np.load(work/"native8.npy",allow_pickle=False)
            assert np.array_equal(decoded,img)
        else:
            decoded=tile(8)
        record["stored"]=list(decoded.shape[:2])
        record["pixel_hash"]=hashlib.sha256(decoded.tobytes()).hexdigest()
        record["red_range"]=[int(decoded[:,:,0].min()),int(decoded[:,:,0].max())]
        print(which,record,flush=True)
        dump(D/"chart.json",data)
    a,b,c=(data[x] for x in ("stock","sockets","next"))
    assert a["sockets"]==c["sockets"]
    assert a["stored"]==b["stored"]==[384,384] and c["stored"]==[768,768]
    for offset,target,base in [(0,192,[0,223,0]),(4,213,[206,223,85])]:
        for j in range(2):
            old=a["sockets"][offset+j]
            assert old==base and b["sockets"][offset+j]==[target]*3
        assert a["sockets"][offset+2:offset+4]==b["sockets"][offset+2:offset+4]==[base,[223]*3]


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    lease()
    footprint()
    run=Run(FROZEN)
    run.valid()
    for task in sys.argv[1:] or ("film","charts"):
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            if task=="film": film(Path(tmp),run)
            elif task=="charts": charts(Path(tmp))
            else: raise ValueError(task)
    lease()
    footprint()
