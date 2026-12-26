"""R26 progressive independent raw Cycles references, in the project's display transform."""
import hashlib
import math

import numpy as np
from PIL import Image

from paired_instance import read
from plan import check, complete, digest, regions, progression, STRIDE, write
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
    return psnr_stats(sse,a.size)


def psnr_stats(sse,values):
    check(type(values) is int and values>0 and type(sse) is int and 0<=sse<=255**2*values,
          "invalid RGB8 reference error")
    # Compare unrounded integers for the strict 40 dB decision. JSON cannot
    # encode infinity, so display identical quantized films as null + SSE=0.
    db=10*math.log10(255**2*values/sse) if sse else None
    return dict(sse=sse,values=values,db=db,above_floor=10000*sse<255**2*values)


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


def linear_sha(rgb):
    return hashlib.sha256(rgb.astype("<f4").tobytes()).hexdigest()


def arm(job,seed):
    return (job.get("reference_seed",233),9941).index(seed % STRIDE)


def combine(ctx,sums,parts):
    """Keep linear f64 accumulation and normalize only after both arms have equal weight."""
    weights=[sum(p[3] for p in parts if arm(ctx.job,p[0])==i) for i in (0,1)]
    check(weights[0]==weights[1] and weights[0]>0,"unbalanced raw reference")
    a,b=(s/weights[0] for s in sums)
    check(np.isfinite(a).all() and np.isfinite(b).all(),"invalid reference sum")
    ctx.ref=(a+b)*.5
    ctx.sigma=noise_envelope(a,b)
    ctx.refhash=linear_sha(ctx.ref)
    witnesses=[linear_sha(a),linear_sha(b)]
    check(witnesses[0]!=witnesses[1],"identical linear seed witnesses")
    doc=dict(mean=ctx.refhash,seeds=list(dict.fromkeys(p[0] for p in parts)),sha256=witnesses,
             sigma=hashlib.sha256(ctx.sigma.astype("<f8").tobytes()).hexdigest(),block=BLOCK)
    return a,b,doc


def view_name(label,rounds):
    return label+"-view"+(str(rounds) if rounds>1 else "")


def evaluate(ctx,registered,sums,parts,hashes,history):
    rounds=complete(parts,ctx.job)
    left,right,evidence=combine(ctx,sums,parts)
    files=[]
    for name,image in zip(("reference","reference-0","reference-1"),(ctx.ref,left,right)):
        path=ctx.temp/(name+".rgb")
        raw=image.astype("<f4")
        check(np.isfinite(raw).all(),"non-finite reference")
        raw.tofile(path)
        files.append((name,path))
    tag=view_name(ctx.label,rounds)
    with ctx.queue.take(tag) as t:
        ctx.display(t,"display",files)
        write(t.path/"linear.json",evidence)
    with Image.open(ctx.out/"reference.png") as img:
        check(img.mode=="RGB" and img.size==(ctx.w,ctx.h),"mismatched display target")
        ctx.boxes=regions(ctx.job,np.asarray(img)) if registered is None else registered
    ctx.psnr=crosscheck(ctx.out,ctx.boxes)
    n=sum(p[3] for p in parts)//2
    print("RAW PSNR",ctx.label,n,"per arm",ctx.psnr["full"],flush=True)
    for _,path in files:
        path.unlink()
    history.append(dict(per_arm=n,view=tag,full=ctx.psnr["full"]))
    if ctx.psnr["full"]["above_floor"]:
        ctx.reference_tickets.append(tag)
        write(ctx.out/"reference.json",dict(samples=parts,transport=ctx.identity,
              tickets=ctx.reference_tickets,sha256=ctx.refhash,boxes=ctx.boxes,history=history,
              display=digest(ctx.out/"reference.png"),inputs=sorted(hashes),psnr=ctx.psnr))
        return True
    return False


class ReferencePending(RuntimeError):
    pass


def acquire(ctx,registered,studio,checkpoint=None,max_rounds=None):
    """No scored pair is launched before convergence. One render per FIFO lease."""
    saved=checkpoint.restore(ctx) if checkpoint else None
    if saved is None:
        # Legacy means are unusable. An individually verified raw seed from
        # the short film can initialize the first arm only.
        parts,hashes,initial=raw_cache.restore(ctx,studio,require_separate=True) or ([],set(),None)
        check(len(parts)<=1 and (not parts or parts[0][1]==parts[0][3]),"cannot split a cached mean")
        sums=[initial,None]
        history=[]
        if checkpoint and parts:
            checkpoint.save(ctx,parts,sums,history)
    else:
        parts,hashes,sums,history=saved
    while True:
        round_no=len(history)+1
        if max_rounds is not None and round_no>max_rounds:
            raise ReferencePending(f"{ctx.label} still <=40 dB after {round_no-1} rounds")
        schedule=progression(ctx.job,round_no)
        check(parts==schedule[:len(parts)],"inconsistent reference prefix")
        for index,entry in enumerate(schedule[len(parts):],start=len(parts)):
            tag=ctx.label+f"-ref{index:02}"
            with ctx.queue.take(tag) as t:
                _,r,path=ctx.cycles(t,entry,True)
            ctx.reference_tickets.append(tag)
            sha=r["rgb_sha256"]
            check(sha not in hashes,"reference samples repeated")
            hashes.add(sha)
            image=read(path,ctx.shape,sha)
            path.unlink()
            i=arm(ctx.job,entry[0])
            if sums[i] is None:
                sums[i]=np.zeros(ctx.shape,dtype=np.float64)
            sums[i]+=image*entry[3]
            parts.append(entry)
            if checkpoint:
                checkpoint.save(ctx,parts,sums,history)
        if evaluate(ctx,registered,sums,parts,hashes,history):
            return
        if checkpoint:
            checkpoint.save(ctx,parts,sums,history)
