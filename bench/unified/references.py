"""Reference-only reference generator. No Neo build, scored frames or holdout access."""
from pathlib import Path
import fcntl
import shutil
import tempfile
import time

from engine import Frame
from leases import Queue, StopDevice
from plan import check, checksum, data, digest, quality_frames, write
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
    return sorted(jobs,key=lambda j:j["frames"])


def entries(options,jobs,machine):
    for job in jobs:
        for index in quality_frames(job):
            ctx=Frame(job,index,options.output,options.output,None,options.blender,options.assets)
            yield ctx.label, Entry(options.reference_cache,ctx,machine)


def missing_entries(options,jobs,machine):
    return [label for label,e in entries(options,jobs,machine) if not e.manifest.is_file()]


def require_entries(options,plan,machine):
    """Still timing may start before the 19 independent film references are ready."""
    jobs=selected(plan,None)
    stills=[j for j in jobs if j["frames"]==1]
    missing=missing_entries(options,stills,machine)
    check(not missing,f"run references first: {len(missing)} stills missing, {missing[:5]}")
    if options.stills_only:
        return stills
    film=[j for j in jobs if j["frames"]>1]
    missing=missing_entries(options,film,machine)
    if missing:
        print("STILLS ONLY: film pending,",len(missing),"sampled references missing",flush=True)
        return stills
    return jobs


def publish_stills(options,stills,machine,revision):
    """Announce the complete still set before queuing even the first film block."""
    files={}
    for label,entry in entries(options,stills,machine):
        check(entry.manifest.is_file() and data(entry.manifest)["keys"]==entry.keys,
              "still reference missing or stale: "+label)
        files[label]=dict(key=entry.key,manifest=digest(entry.manifest))
    path=options.reference_cache/("stills-ready-"+checksum(files)+".json")
    if not path.exists():
        write(path,dict(stills=files,revision=revision,published=time.time()))
    check(data(path)["stills"]==files,"changed still handoff")
    print("STILLS READY",len(files),path,flush=True)
    return path.name


def generate(options,plan,revision,machine):
    stills=[j for j in selected(plan,None) if j["frames"]==1]
    jobs=stills if options.stills_only else selected(plan,options.only)
    full_stills=all(j in jobs for j in stills)
    root=options.reference_cache
    root.mkdir(parents=True,exist_ok=True)
    # Prevent independent runs from multiplying FIFO positions. No queue change.
    with (root/".generator").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(not (root/"STOP.json").exists(),"device stop recorded, inspect tickets")
        check(shutil.disk_usage(root).free>=options.start_free_gib*GIB,"insufficient reference disk space")
        registration=getattr(options,"registration",None)
        queue=Queue(root,minimum=options.ticket_free_gib*GIB,registration=registration)
        progress=dict(revision=revision,studio=checksum(machine),started=time.time(),
                      registration=registration,requested=[j["id"] for j in jobs],frames=[])
        journal=root/f"generation-{time.time_ns()}.json"
        write(journal,progress)
        for job in jobs:
            if job["frames"]>1:
                if not all(x["ready"] for x in progress["frames"]):
                    break
                if not (registration and registration["role"]=="references" and options.only):
                    progress["stills_ready"]=publish_stills(options,stills,machine,revision)
                write(journal,progress)
            boxes=None
            for frame in quality_frames(job):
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
                        row.update(ready=True,legacy_first_block=(store.folder/"cache.json").is_file(),
                                   per_arm=doc["history"][-1]["per_arm"],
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
        progress.update(finished=time.time(),ready=all(x["ready"] for x in progress["frames"])
                        and len(progress["frames"])==sum(len(quality_frames(j)) for j in jobs))
        if full_stills and progress["ready"] and "stills_ready" not in progress:
            progress["stills_ready"]=publish_stills(options,stills,machine,revision)
        write(journal,progress)
        check(progress["ready"],"incomplete references, see "+str(journal))
        print("VERIFIED",len(progress["frames"]),"reference entries",journal,flush=True)
