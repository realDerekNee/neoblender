"""R24 independent raw Cycles references, in the project's display transform."""
import hashlib
import math

import numpy as np
from PIL import Image

from paired_instance import read
from plan import check, complete, digest, regions, samples, write
import raw_cache

MIN_DB = 40.0
BLOCK = 8


def noise_envelope(left, right):
    """Per-channel local noise of the mean, from two equal independent estimates.

    E[(A-B)^2/4] = Var((A+B)/2). Pool energy on fixed 8x8 sensor tiles,
    accounting for partial borders. Never learn a tolerance from a Neo film.
    """
    check(left.shape == right.shape and left.ndim == 3 and left.shape[2] == 3, "reference shape")
    h,w,_ = left.shape
    ys,xs = (np.arange(0,n,BLOCK) for n in (h,w))
    area = np.minimum(BLOCK,h-ys)[:,None] * np.minimum(BLOCK,w-xs)
    energy = np.square(left.astype(np.float64) - right)
    pooled = np.add.reduceat(np.add.reduceat(energy,ys,axis=0),xs,axis=1)
    sigma = .5*np.sqrt(pooled/area[:,:,None])
    check(np.isfinite(sigma).all(), "non-finite reference noise")
    return sigma


def display_psnr(a,b):
    check(a.shape==b.shape and a.ndim==3 and a.shape[-1]==3 and a.size and
          a.dtype==b.dtype==np.uint8, "reference films require full RGB8")
    diff=a.astype(np.int32)-b
    sse=int(np.sum(diff*diff,dtype=np.int64))
    # JSON has no finite representation of positive infinity.
    db=10*math.log10(255**2*a.size/sse) if sse else None
    return dict(sse=sse,values=a.size,db=db,above_floor=db is None or db>MIN_DB)


def crosscheck(folder, boxes):
    files=[folder/f"reference-{i}.png" for i in (0,1)]
    frames=[]
    for path in files:
        with Image.open(path) as im:
            check(im.mode=="RGB" and im.format=="PNG","invalid reference display")
            frames.append(np.array(im))
    a,b=frames
    return dict(domain="scene-display-rgb8",floor_db=MIN_DB,display=[digest(p) for p in files],
                full=display_psnr(a,b),
                windows=[dict(box=box,**display_psnr(a[y:y+h,x:x+w],b[y:y+h,x:x+w]))
                         for box in boxes for _,x,y,w,h in [box]])


def acquire(ctx, registered, studio):
    # v1 short film frames contain a single validated raw seed. Never
    # substitute a historical two-seed average for a convergence test.
    parts,hashes,initial=raw_cache.restore(ctx,studio,require_separate=True) or ([],set(),None)
    check(len(parts)<=1 and (not parts or parts[0][1]==parts[0][3]), "cannot split a cached mean")
    sums={} if not parts else {parts[0][0]:initial}
    for index,entry in enumerate(samples(ctx.job)):
        if index<len(parts):
            continue
        tag=ctx.label+f"-ref{index:02}"
        with ctx.queue.take(tag) as t:
            _,r,path=ctx.cycles(t,entry,True)
        ctx.reference_tickets.append(tag)
        sha=r["rgb_sha256"]
        check(sha not in hashes,"reference samples repeated")
        hashes.add(sha)
        image=read(path,ctx.shape,sha)
        path.unlink()
        seed=entry[0]
        if seed not in sums:
            sums[seed]=np.zeros_like(image,dtype=np.float64)
        sums[seed]+=image*entry[3]
        parts.append(entry)
    complete(parts,ctx.job)
    check(len(sums)==2,"need two reference seeds")
    n=ctx.job["ref"]//2
    for value in sums.values():
        value/=n
    left,right=sums.values()
    ctx.ref=(left+right)*.5
    ctx.sigma=noise_envelope(left,right)
    files=[]
    for name,image in zip(("reference","reference-0","reference-1"),(ctx.ref,left,right)):
        path=ctx.temp/(name+".rgb")
        raw=image.astype("<f4")
        check(np.isfinite(raw).all(),"non-finite reference")
        raw.tofile(path)
        files.append((name,path))
    ctx.refhash=digest(files[0][1])
    witnesses=[digest(p) for _,p in files[1:]]
    check(witnesses[0]!=witnesses[1],"identical linear seed witnesses")
    tag=ctx.label+"-view"
    with ctx.queue.take(tag) as t:
        ctx.display(t,"display",files)
        write(t.path/"linear.json",dict(mean=ctx.refhash,seeds=list(sums),sha256=witnesses,
              sigma=hashlib.sha256(ctx.sigma.astype("<f8").tobytes()).hexdigest(),block=BLOCK))
    ctx.reference_tickets.append(tag)
    with Image.open(ctx.out/"reference.png") as img:
        check(img.mode=="RGB" and img.size==(ctx.w,ctx.h),"mismatched display target")
        ctx.boxes=regions(ctx.job,np.asarray(img)) if registered is None else registered
    ctx.psnr=crosscheck(ctx.out,ctx.boxes)
    print("RAW PSNR",ctx.label,n,"per seed",ctx.psnr["full"],flush=True)
    write(ctx.out/"reference.json",dict(samples=parts,transport=ctx.identity,
          tickets=ctx.reference_tickets,sha256=ctx.refhash,boxes=ctx.boxes,
          display=digest(ctx.out/"reference.png"),inputs=sorted(hashes),psnr=ctx.psnr))
    for _,path in files:
        path.unlink()
