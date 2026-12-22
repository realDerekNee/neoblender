"""A-only Studio reference generator. No Neo build, scored frames or holdout access."""
from pathlib import Path
import fcntl
import shutil
import tempfile
import time

from engine import Frame
from leases import Queue, StopDevice
from plan import check, checksum, write
from raw_pair import ReferencePending
from reference_cache import Entry, prepare

GIB=1<<30


def selected(plan,only):
    jobs=plan["development"]
    if only:
        check(len(set(only))==len(only) and set(only)<={j["id"] for j in jobs},
              "references accepts unique development scene IDs only")
        jobs=[j for j in jobs if j["id"] in only]
    check(all("size_bytes" not in job for job in jobs),"sealed input")
    return jobs


def require_entries(options,plan,machine):
    """Fail before starting GPU work if the reference-only pass is incomplete."""
    missing=[]
    for job in selected(plan,None):
        for index in range(job["frames"]):
            ctx=Frame(job,index,options.output,options.output,None,options.blender,options.assets)
            entry=Entry(options.reference_cache,ctx,machine)
            if not entry.manifest.is_file():
                missing.append(ctx.label)
    check(not missing,f"run references first: {len(missing)} missing, {missing[:5]}")


def generate(options,plan,revision,machine):
    jobs=selected(plan,options.only)
    root=options.reference_cache
    root.mkdir(parents=True,exist_ok=True)
    # Prevent independent runs from multiplying FIFO positions. No queue change.
    with (root/".generator").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not (root/"STOP.json").exists(),"device stop recorded, inspect tickets")
        check(shutil.disk_usage(root).free>=options.start_free_gib*GIB,"insufficient reference disk space")
        queue=Queue(root,minimum=options.ticket_free_gib*GIB)
        progress=dict(revision=revision,studio=checksum(machine),started=time.time(),
                      requested=[j["id"] for j in jobs],frames=[])
        journal=root/f"generation-{time.time_ns()}.json"
        write(journal,progress)
        for job in jobs:
            boxes=None
            for frame in range(job["frames"]):
                queue.check_space()
                row=dict(scene=job["id"],frame=frame)
                progress["frames"].append(row)
                with tempfile.TemporaryDirectory(dir=root,prefix=".scratch-") as tmp:
                    ctx=Frame(job,frame,Path(tmp),Path(tmp),queue,options.blender,options.assets)
                    store=Entry(root,ctx,machine)
                    row.update(key=store.key,hit=store.manifest.exists())
                    print("REFERENCE",ctx.label,store.key,"hit" if row["hit"] else "building",flush=True)
                    write(journal,progress)
                    try:
                        doc=prepare(ctx,store,machine,revision,boxes,options.max_rounds)
                        boxes=ctx.boxes
                        row.update(ready=True,per_arm=doc["history"][-1]["per_arm"],
                                   db=doc["psnr"]["full"]["db"],rounds=len(doc["history"]))
                    except Exception as exc:
                        row.update(ready=False,error=str(exc),kind=type(exc).__name__)
                        if isinstance(exc,StopDevice):
                            write(root/"STOP.json",dict(reason=str(exc),at=time.time(),scene=ctx.label))
                            raise
                        if isinstance(exc,ReferencePending):
                            print("PAUSED",str(exc),flush=True)
                        else:
                            print("UNUSABLE",ctx.label,repr(exc),flush=True)
                        # No implicit retry. A later frame cannot define frame-zero boxes.
                        break
                    finally:
                        write(journal,progress)
        progress.update(finished=time.time(),ready=all(x["ready"] for x in progress["frames"]))
        write(journal,progress)
        check(progress["ready"],"incomplete references, see "+str(journal))
        print("VERIFIED",len(progress["frames"]),"reference entries",journal,flush=True)
