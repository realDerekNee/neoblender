"""Separate repeatability of rendered RGB and auxiliary buffers from a version change."""
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile

import numpy as np
from confirm import load, candidate, prior, WORK, sha, write, assess


def run():
    assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text())==os.getppid()
    src=prior/"neo64/actual-rr-hair"
    rows=[]
    quality=[]
    seeds=(117,158)
    refs=[np.fromfile(prior/f"ref512/base/{s}.exr.Combined.f32","<f4").reshape(128,228,3)
          for s in (42,83)]
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        out=Path(tmp)/"scene"
        spec=load(src,out)
        env=dict(os.environ,NB_DUMP_AOV=str(out/"probe"),NB_RENDER_CORE="1",NB_ADAPTIVE="0",
                 NB_DEBUG="1",NB_STILL_GLOBAL_LIGHTS="0",NB_R8_PASS="0")
        films={"archive":[src/f"h512-{i}.aov" for i in range(2)]}
        for tag,binary in (("r8a",prior/"verified"),("r9a",candidate),("r9b",candidate),("r8b",prior/"verified")):
            job=dict(out=str(out),height=spec["height"],ref=True,probe=True,runs=2,spp=512,seed=117,tag=tag)
            p=sp.run(["nice","-n","12",binary,json.dumps(job)],env=env,check=True,
                     stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
            result,=[json.loads(line[7:]) for line in p.stdout.splitlines() if line.startswith("RESULT ")]
            assert result["device"]=="metal" and result["denoiser"]=="none" and "Metal retry" not in p.stdout
            assert tuple(result["seeds"])==seeds
            films[tag]=[out/f"{tag}-{i}.aov" for i in range(2)]
            print(tag,result["trace_ms"],flush=True)
        for i,seed in enumerate(seeds):
            data={tag:np.fromfile(files[i],"<f4",offset=8).astype(float).reshape(3,128,228,3)
                  for tag,files in films.items()}
            for tag,buffers in data.items():
                stats=assess(*refs,buffers[0])
                quality.append(dict(seed=seed,version=tag,frame=sha(films[tag][i]),**stats))
            for a,b in combinations(data,2):
                for channel,left,right in zip(("rgb","albedo","normal"),data[a],data[b]):
                    delta=right-left
                    rows.append(dict(seed=seed,left=a,right=b,channel=channel,
                               max_abs=float(np.max(np.abs(delta))),
                               nrmse_pct=100*np.linalg.norm(delta)/np.linalg.norm(left),
                               pixels=int(np.any(delta!=0,axis=2).sum())))
    write(WORK/"d110-repeats.csv",rows)
    write(WORK/"d110-quality.csv",quality)
    assert all(v["passed"] and v["local_diagnostic"] for v in quality)
    for q in ("rgb","albedo","normal"):
        for mode in (True,False):
            subset=[r for r in rows if r["channel"]==q and r["left"]!="archive"
                    and (r["left"][:2]==r["right"][:2])==mode]
            print(q,"same version" if mode else "between",max(r["nrmse_pct"] for r in subset))


if __name__=="__main__":
    run()
