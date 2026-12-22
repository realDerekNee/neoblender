"""Immutable Cycles reference entries. No Neo films, timings or hot-frame caches."""
from contextlib import contextmanager
import fcntl
import inspect
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image

import cycles_policy
from plan import HERE, ROOT, VERSION, check, checksum, complete, data, digest, progression, regions, write
import raw_cache
import raw_pair
import release_policy

DEFAULT = ROOT / "target/references-v2"
IMAGES = ("reference.png","reference-0.png","reference-1.png")
SCHEMA = "paired-linear-v2"


def fingerprint(ctx,studio):
    job=ctx.job
    check("size_bytes" not in job and studio["version"]==VERSION,"unregistered reference input")
    inputs=data(HERE/"assets.json")
    if ctx.instance:
        prefix="/".join(job["source"].split("/")[:2])+"/"
        assets={k:v for k,v in inputs.items() if k.startswith(prefix)}
    else:
        assets={job[k]:inputs[job[k]] for k in ("source","blend","ir") if k in job}
    check(assets.get(job["source"])==job["source_sha256"],"unregistered project")
    settings={k:v for k,v in ctx.cfg.items() if k not in ("scratch","blend","ir")}
    # Version the reference producer, not the Neo renderer, run directory, or
    # application commit. A rendering-only change must not invalidate this cache.
    workers=["bench/unified/blender_job.py"]
    deps={}
    if ctx.instance:
        workers+=["bench/huge/project.py","bench/integrated/raw_passes.py"]
        for fn in (release_policy.compositor_active,release_policy.pin_timing_seed):
            deps[fn.__name__]=checksum(inspect.getsource(fn))
    if "ir" in job:
        workers+=sorted(str(p.relative_to(ROOT)) for p in (ROOT/"neoblender_bridge").rglob("*.py"))
    return dict(schema=SCHEMA,scene=job["id"],frame=ctx.frame,backend=job["backend"],
                inputs=assets,settings=settings,dependencies=deps,producer={k:digest(ROOT/k) for k in workers},
                studio={k:studio[k] for k in ("machine","version","blender","oidn","os","chip")},
                policy=cycles_policy.RAW_POLICY,profile="Metal RT linear, no adaptive or denoise",
                roots=[job.get("reference_seed",233),9941],stride=cycles_policy.STRIDE,
                initial=job["ref"],samples_per_call=min(job["ref"]//2,1024),
                gate=dict(min_exclusive_db=raw_pair.MIN_DB,domain="scene-display-rgb8",sigma=raw_pair.BLOCK))


def atomic_array(path,arr):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.save(f,arr,allow_pickle=False)
    tmp.replace(path)


def pack(path,sums):
    # Byte planes compress the large zero fields in exact floating-point sums.
    # No quantization of either stream, including for replay's local noise bound.
    with path.open("wb") as f:
        np.savez_compressed(f,**{k:s.astype("<f8",copy=False).view("u1").reshape(-1,8).T.copy()
                                 for k,s in zip(("a","b"),sums)})


def unpack(path,shape):
    with np.load(path,allow_pickle=False) as arrays:
        for name in ("a","b"):
            array=arrays[name]
            check(array.shape==(8,int(np.prod(shape))) and array.dtype==np.uint8,"wrong cache extent")
            yield array.T.copy().view("<f8").reshape(shape)


class Entry:
    def __init__(self,root,ctx,studio):
        self._locate(root,ctx,fingerprint(ctx,studio))

    def _locate(self,root,ctx,keys):
        self.keys=keys
        self.key=checksum(self.keys)
        self.path=root/ctx.job["id"]/("5.3.0-"+VERSION)/f"{ctx.frame:03}"/self.key
        self.folder=self.path/ctx.job["id"]/f"{ctx.frame:03}"
        self.manifest=self.path/"manifest.json"
        self.checkpoint=self.path/"pending.json"
        self.tickets=self.path/"tickets"

    @contextmanager
    def writer(self):
        self.path.mkdir(exist_ok=True,parents=True)
        with (self.path/".writer").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.folder.mkdir(exist_ok=True,parents=True)
            self.tickets.mkdir(exist_ok=True)
            check(not self.manifest.exists(),"final reference is immutable")
            yield

    def save(self,ctx,parts,sums,history):
        """Commit a complete block before advancing the cursor. Keep two rolling sums."""
        old=data(self.checkpoint) if self.checkpoint.exists() else {"arrays":[None,None],"parts":[]}
        records=old["arrays"][:]
        if len(parts)>len(old["parts"]):
            i=raw_pair.arm(ctx.job,parts[-1][0])
            f=self.path/f"arm{i}-{len(parts)}.npy"
            atomic_array(f,sums[i])
            records[i]=[f.name,digest(f)]
        write(self.checkpoint,dict(key=self.key,parts=parts,transport=ctx.identity,
                                   arrays=records,history=history))
        for row in old["arrays"]:
            if row and row not in records:
                self.discard(row)

    def discard(self,row):
        name,sha=row
        p=self.path/name
        check(p.parent==self.path and name.startswith(("arm0-","arm1-")) and name.endswith(".npy")
              and not p.is_symlink() and digest(p)==sha,"invalid rolling checkpoint")
        p.unlink()

    def restore(self,ctx):
        if not self.checkpoint.exists():
            return None
        d=data(self.checkpoint)
        parts=list(map(tuple,d["parts"]))
        history=d["history"]
        schedule=progression(ctx.job,len(history)+1)
        check(d["key"]==self.key and parts and parts==schedule[:len(parts)]
              and (not history or len(parts)>=len(schedule)-2)
              and all(not r["full"]["above_floor"] for r in history),"invalid reference resume point")
        ctx.bind_transport(d["transport"])
        sums=[None,None]
        for i,item in enumerate(d["arrays"]):
            positions=[n+1 for n,x in enumerate(parts) if raw_pair.arm(ctx.job,x[0])==i]
            if not positions:
                check(item is None,"unexpected stream")
                continue
            p=self.path/f"arm{i}-{positions[-1]}.npy"
            check(not p.is_symlink() and item==[p.name,digest(p)],"changed reference checkpoint")
            sums[i]=np.load(p,allow_pickle=False)
            check(sums[i].shape==ctx.shape and sums[i].dtype==np.float64 and np.isfinite(sums[i]).all(),
                  "invalid checkpoint film")
        hashes=set()
        for i,part in enumerate(parts):
            name=ctx.label+f"-ref{i:02}"
            legacy=i==0 and (self.folder/"cache.json").is_file()
            hashes.add(raw_cache.raw_ticket(self.path,name,part,ctx.identity,ctx.instance,legacy))
            ctx.reference_tickets.append(name)
        check(len(hashes)==len(parts),"duplicate raw input on resume")
        return parts,hashes,sums,history

    def orphaned(self,ctx):
        # An interrupted writer may have left evidence outside its committed
        # prefix. Preserve it away from the next exclusive ticket directory.
        row=data(self.checkpoint) if self.checkpoint.exists() else {"parts":[],"history":[]}
        keep={ctx.label+f"-ref{i:02}" for i in range(len(row["parts"]))}
        keep.update(h["view"] for h in row["history"])
        pending=[p for p in self.tickets.iterdir() if p.name not in keep]
        if not row["parts"] and (self.folder/"cache.json").exists():
            pending.append(self.folder/"cache.json")
        if pending:
            dest=self.path/f"interrupted-{time.time_ns()}"
            dest.mkdir()
            for p in pending:
                p.rename(dest/p.name)

    def publish(self,ctx,revision):
        from quality import reference_evidence
        doc,proof=reference_evidence(ctx.job,ctx.frame,self.path)
        ctx.reference_tickets=[]
        parts,_,sums,_=self.restore(ctx)
        ctx.reference_tickets=doc["tickets"]
        _,_,linear=raw_pair.combine(ctx,sums,parts)
        check(proof==linear,"accumulated films differ from the display witnesses")
        scratch=self.path/"pair.npz.part"
        pack(scratch,sums)
        final=self.path/"pair.npz"
        scratch.replace(final)
        loaded=list(unpack(final,ctx.shape))
        check(all(np.array_equal(x,y) for x,y in zip(sums,loaded)),"lossy cache write")
        paths=[final,self.folder/"reference.json",*(self.folder/f for f in IMAGES)]
        if (self.folder/"cache.json").is_file():
            paths.append(self.folder/"cache.json")
        paths.extend(self.tickets/tag/"lease.json" for tag in doc["tickets"])
        hashes={str(p.relative_to(self.path)):digest(p) for p in paths}
        write(self.manifest,dict(keys=self.keys,revision=revision,created=time.time(),files=hashes))
        # The durable manifest is published last. Remove only this writer's scratch sums.
        for row in data(self.checkpoint)["arrays"]:
            self.discard(row)
        self.checkpoint.unlink()

    def load(self,ctx,registered=None,materialize=False):
        """Validate both independent films and evidence before using a cached mean."""
        from quality import reference_evidence
        check(self.manifest.is_file() and not self.manifest.is_symlink(),"missing R26 reference "+ctx.label)
        meta=data(self.manifest)
        check(checksum(meta["keys"])==self.key and meta["keys"]==self.keys,"reference key mismatch")
        if "imported" in meta:
            from portable_refs import validate_import
            validate_import(self,meta)
        else:
            check(not (self.path/"source-manifest.json").exists(),"missing import provenance")
        doc,proof=reference_evidence(ctx.job,ctx.frame,self.path)
        paths=[self.path/"pair.npz",self.folder/"reference.json",*(self.folder/f for f in IMAGES)]
        if (self.folder/"cache.json").is_file():
            paths.append(self.folder/"cache.json")
        paths.extend(self.tickets/tag/"lease.json" for tag in doc["tickets"])
        for p in paths:
            check(not p.is_symlink() and p.resolve().is_relative_to(self.path.resolve())
                  and digest(p)==meta["files"][str(p.relative_to(self.path))],"changed R26 cache file "+p.name)
        identity=doc["transport"]
        if materialize and "imported" in meta:
            from portable_refs import timing_identity
            identity=timing_identity(identity,ctx.queue.local_devices)
        ctx.bind_transport(identity)
        _,_,linear=raw_pair.combine(ctx,list(unpack(self.path/"pair.npz",ctx.shape)),doc["samples"])
        check(linear==proof and ctx.refhash==doc["sha256"],"cached linear evidence mismatch")
        with Image.open(self.folder/"reference.png") as img:
            check(img.mode=="RGB" and img.size==(ctx.w,ctx.h),"invalid cached reference display")
            ctx.boxes=regions(ctx.job,np.asarray(img)) if registered is None else registered
        ctx.psnr=raw_pair.crosscheck(self.folder,ctx.boxes)
        check(ctx.psnr["full"]["above_floor"] and ctx.psnr["full"]==doc["psnr"]["full"],
              "cached raw pair has not converged")
        ctx.reference_tickets=doc["tickets"]
        if materialize:
            # Timed jobs carry complete, independently verifiable receipts but no
            # duplicate high-precision cache. A run remains auditable after eviction.
            dst=ctx.out.parents[1]/"tickets"
            for name in doc["tickets"]:
                shutil.copytree(self.tickets/name,dst/name)
            for fname in IMAGES+("cache.json",):
                if (self.folder/fname).exists():
                    shutil.copy2(self.folder/fname,ctx.out/fname)
            write(ctx.out/"reference.json",dict(doc,boxes=ctx.boxes,psnr=ctx.psnr))
            write(ctx.out/"v2.json",dict(key=self.key,manifest=digest(self.manifest),revision=meta["revision"],
                                          imported=meta.get("imported"),
                                          frame=ctx.frame,linear=ctx.refhash,tickets=ctx.reference_tickets))
        return doc


def prepare(ctx,store,studio,revision,registered,max_rounds=None):
    """Run on an exclusive per-entry directory. The caller still owns the common queue."""
    if store.manifest.exists():
        return store.load(ctx,registered)
    with store.writer():
        store.orphaned(ctx)
        previous=ctx.queue.dir
        try:
            ctx.out=store.folder
            ctx.queue.dir=store.tickets
            raw_pair.acquire(ctx,registered,studio,store,max_rounds)
            store.publish(ctx,revision)
            return data(ctx.out/"reference.json")
        finally:
            ctx.queue.dir=previous
