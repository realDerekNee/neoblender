"""Fill in every pre-exposure production stage for the two-chunk regression."""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

from lineage import D,HERE,sha
from chunks import sample

sys.path.insert(0,str(HERE.parent/"r11"))
from drive import Run,STAGE,footprint,snapshot,dump,lease
from library import measure

OUT=STAGE/"chunk-steps"
SERIES=json.loads((D/"source.json").read_text())["steps"]
EXTRA=SERIES[1:6]


def build():
    assert Path(os.environ["CARGO_TARGET_DIR"]).resolve()==STAGE/"target"
    OUT.mkdir(exist_ok=True)
    for record in EXTRA:
        step=record["step"]
        v=Run(record["commit"])
        ref=v.valid()
        with tempfile.TemporaryDirectory(dir=OUT) as folder:
            footprint()
            src=Path(folder)
            snapshot(src,v.rev)
            engine=src/"crates/neoblender-render"
            for name in ("build.rs","src/metal_pt.metal","examples/production.rs"):
                (engine/name).touch(exist_ok=True)
            sp.run(["nice","-n","15","cargo","build","--locked","--offline","--release",
                    "-j","3","-p","neoblender-render","--example","production"],cwd=src,check=True)
            dest=OUT/str(step)
            shutil.copy(STAGE/"target/release/examples/production",dest)
            code,size,metal=measure(dest,(engine/"src/metal_pt.metal").read_bytes())
            assert metal==ref["metallib_sha256"] and size==ref["metallib_bytes"]
            dump(OUT/(str(step)+".json"),dict(step=step,commit=v.rev,binary=code,metal=metal))
            print("compiled",step,code,flush=True)
    footprint()


def check():
    lease()
    rows=[]
    for record in EXTRA:
        step=record["step"]
        exe=OUT/str(step)
        source=json.loads((OUT/(str(step)+".json")).read_text())
        assert record["commit"]==source["commit"] and source["binary"]==sha(exe.read_bytes())
        for gain in (1,0):
            lease()
            rgb=sample(exe,gain,stock=True)
            row=dict(**source,gain=gain,seeds=[42,43],spp=8,exit=0,peak=int(rgb.max()),rgb=sha(rgb.tobytes()))
            rows.append(row)
            print("stage",step,gain,row["peak"],row["rgb"],flush=True)
            dump(D/"chunk-steps.json",rows)
        assert rows[-2]["rgb"]==rows[-1]["rgb"] and rows[-1]["peak"]>0
    lease()
    footprint()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    if sys.argv[1:]==["build"]: build()
    else: check()
