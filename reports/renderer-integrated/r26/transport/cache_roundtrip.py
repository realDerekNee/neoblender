"""Offline R26 kit exercise. Uses 8x8 synthetic films and a private temporary lock only.
Run with Python from the unpacked R26 source root, no assets or Blender required.
"""
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path.cwd()/"bench/unified"))
import engine, leases, plan, quality, references, run
from test_r26 import Progressive


def exercise():
    f=Progressive()
    f.setUp()
    try:
        opts=run.arguments(["references","--reference-cache",str(f.cache)])
        opts.blender=Path("no-gpu")
        opts.output=opts.assets=f.root
        jobs=plan.sequence()

        def fake(ctx,ticket,tag,script,opts,hook=None):
            job=dict(ctx.cfg,**opts)
            if "range" not in job:
                return f.worker(ticket,tag,script,job,hook)
            seed,n,offset,count=job["range"]
            doc=f.worker(ticket,tag,script,dict(job,range=[seed,count,0,count]),hook)
            if n!=count or seed>100000:
                # Distinct synthetic samples in each disjoint native subset.
                dst=Path(job["dest"])
                film=np.fromfile(dst,dtype="<f4")
                film[0]+=offset*1.e-8+(seed//100000)*1.e-6
                film.tofile(dst)
                doc["sample_range"]=[seed,n,offset,count]
                doc["sampling"]["use_sample_subset"]=n!=count
                doc["rgb_sha256"]=plan.digest(dst)
                plan.write(ticket.path/(tag+".json"),doc)
            return doc

        with patch.object(references,"Queue",return_value=f.queue), \
             patch.object(engine.Frame,"bg",fake), patch.object(engine.Frame,"pair",side_effect=AssertionError), \
             patch("raw_pair.regions",return_value=f.boxes),patch("reference_cache.regions",return_value=f.boxes), \
             redirect_stdout(sys.stderr):
            references.generate(opts,jobs,"cold",f.machine)
            references.require_entries(opts,jobs,f.machine)
            count=len(f.calls)
            with patch.object(engine.Frame,"bg",side_effect=AssertionError):
                references.generate(opts,jobs,"warm",f.machine)
                reports={r["revision"]:r for r in map(plan.data,f.cache.glob("generation-*.json"))}
                for name in ("cold","warm"):
                    rows=reports[name]["frames"]
                    assert len(rows)==32 and len({r["key"] for r in rows})==32
                    assert [r["frame"] for r in rows if r["scene"]=="film"]==list(range(0,181,10))
                    assert all(x["scene"]!="film" for x in rows[:13])
                    ready=plan.data(f.cache/reports[name]["stills_ready"])
                    assert len(ready["stills"])==13
                    assert all(r["ready"] and r["hit"]==(name=="warm") for r in rows)
                out=f.root/"measured"
                (out/"tickets").mkdir(parents=True)
                for job in jobs["development"]:
                    for i in plan.quality_frames(job):
                        dst=out/job["id"]/f"{i:03}"
                        dst.mkdir(parents=True)
                        ctx=engine.Frame(job,i,dst,f.root,None,opts.blender,opts.assets)
                        import reference_cache
                        reference_cache.Entry(f.cache,ctx,f.machine).load(ctx,f.boxes,True)
                        ref,_=quality.reference_evidence(job,i,out)
                        assert ref["psnr"]["full"]["above_floor"] and len(ref["history"])>=2
                    assert leases.budget(out,job["id"])["leases"]==0
                assert count==len(f.calls) and not f.queue.lock.exists()
                assert not any((f.cache/j["id"]).exists() for j in jobs["holdout"])
        print(f"Synthetic only: 32 unique keys, 13 stills, 19 sampled film frames, {count} raw calls, "
              "32/32 warm hits, 0 extra renders, 32/32 imported, 0 imported leases charged")
    finally:
        f.doCleanups()


if __name__=="__main__":
    exercise()
