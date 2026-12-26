"""Joint per-seed gates on the actual timed films. No cross-machine or cross-arm joins."""
import json
import math
from statistics import median
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from plan import check, checksum, data, digest, write, quality_frames, film_transport
from detail_gate import sharpness, edge_pass
from equal_noise import score, passes
from paired_instance import warm
import still_parity
import cycles_policy
import raw_cache
import raw_pair


def crop_results(boxes, neo, cy, ref, panel=None, zoom=1):
    check(boxes and all(x.shape==ref.shape and x.ndim==3 and x.shape[-1]==3 and x.dtype==np.uint8
                        for x in (neo,cy,ref)), "unregistered or incompatible films")
    rows=[]
    if panel:
        col=max(x[3] for x in boxes)*zoom+12
        sheet=Image.new("RGB",(col*4,sum(x[4]*zoom+44 for x in boxes)),"#161a21")
        draw=ImageDraw.Draw(sheet)
        top=0
    for i,(title,x,y,w,h) in enumerate(boxes):
        check(w>1 and h>1 and x>=0 and y>=0 and x+w<=ref.shape[1] and y+h<=ref.shape[0],"bad rectangle")
        a,b,r=(v[y:y+h,x:x+w] for v in (neo,cy,ref))
        da,db=(v.astype(np.int32)-r for v in (a,b))
        n,c=(int((v*v).sum(dtype=np.int64)) for v in (da,db))
        edges=sharpness(a,b,r)
        flat_exact=edges["reference_dot"]==0 and n==0
        rows.append(dict(index=i,flat_exact=flat_exact,box=[title,x,y,w,h],neo_sse=n,cycles_sse=c,neo_rmse=math.sqrt(n/r.size),
                         cycles_rmse=math.sqrt(c/r.size),neo_mae=float(abs(da).mean()),cycles_mae=float(abs(db).mean()),
                         **edges,rmse_pass=n<=c,passed=n<=c and (flat_exact or edges["sharpness_pass"] is True)))
        if panel:
            draw.text((4,top+1),f"{i+1}. {title}   x{x} y{y}  {w} x {h}",fill="white")
            for j,(label,arr) in enumerate([("Reference",r),("Cycles",b),("Neo",a),
                                            ("|Neo-ref| x4",np.minimum(abs(da)*4,255).astype(np.uint8))]):
                im=Image.fromarray(arr)
                if zoom!=1:
                    im=im.resize((zoom*w,zoom*h),resample=Image.Resampling.NEAREST)
                draw.text((4+col*j,top+17),label,fill="#d0e6ff")
                sheet.paste(im,(4+col*j,top+34))
            top+=44+h*zoom
    if panel:
        sheet.save(panel)
    return rows


def temporal(triple, previous):
    a,b,ref=[v.astype(np.int16) for v in triple]
    h,w,_=ref.shape
    err=[a-ref,b-ref]
    def mse(d):
        return float(np.square(d,dtype=np.float32).mean(dtype=np.float64))
    def mae(d):
        return float(np.abs(d).mean())
    metrics=dict(full_mse=list(map(mse,err)),center_mae=[mae(e[h//4:h*3//4,w//4:w*3//4]) for e in err])
    if previous is not None:
        prev_ref,prev_err=previous
        mask=np.any(abs(ref-prev_ref)>16,axis=2)
        if mask.any():
            metrics["moving_mae"]=[mae(e[mask]) for e in err]
        metrics["adjacent_mse"]=[mse(e-p) for e,p in zip(err,prev_err)]
    return dict(errors=metrics,passed=all(n<=c for n,c in metrics.values())),(ref,err)


def measure(ctx,seed,previous):
    a,b,row=ctx.pair(seed)
    if row["timing_only"]:
        write(ctx.out/f"seed-{seed}.json",row)
        return previous
    row["neo"]=score(a,ctx.ref)
    row["cycles"]=score(b,ctx.ref)
    row["linear"]=passes(row["neo"],row["cycles"])
    files=[ctx.out/name for name in (f"neo-{seed}.png",f"cycles-{seed}.png","reference.png")]
    triple=[]
    for path in files:
        with Image.open(path) as im:
            check(im.mode=="RGB" and im.size==(ctx.w,ctx.h) and im.format=="PNG","bad display film")
            triple.append(np.array(im))
    panel=ctx.out/f"detail-{seed}.png"
    row["crops"]=crop_results(ctx.boxes,*triple,panel,ctx.job.get("zoom",1))
    row["display"]={p.name:digest(p) for p in files+[panel]}
    if ctx.job["frames"]>1:
        previous_frame,history=previous if previous is not None else (None,None)
        row["temporal"],state=temporal(triple,history)
        row["temporal"].update(previous_sample=previous_frame,
                               interval_frames=ctx.frame-previous_frame if previous_frame is not None else None)
        previous=(ctx.frame,state)
    row["passed"]=qualifies(row,ctx.job["frames"]>1)
    write(ctx.out/f"seed-{seed}.json",row)
    return previous


def qualifies(row,motion):
    if row.get("reference_ok") is not True or not 0<row.get("max_command_ms",0)<100:
        return False
    if row.get("source_verdict","instance") not in ("instance","exact","noise-bounded","source-only"):
        return False
    if not row.get("fresh") or not passes(row["neo"],row["cycles"]) or not row.get("crops"):
        return False
    for box in row["crops"]:
        n,c,e=box["neo_dot"],box["cycles_dot"],box["reference_dot"]
        flat=e==0 and box["neo_sse"]==0
        if box.get("flat_exact")!=flat or (not flat and edge_pass(n,c,e) is not True) or box["neo_sse"]>box["cycles_sse"]:
            return False
    if motion:
        m=row["temporal"]["errors"]
        if (not {"full_mse","center_mae"}.issubset(m) or (row["frame"] and "adjacent_mse" not in m)
                or not all(math.isfinite(n) and math.isfinite(c) and 0<=n<=c for n,c in m.values())):
            return False
    return True


def inspect_ticket(out, name, pair=False):
    root=out/"tickets"/name
    x=data(root/"lease.json")
    check(x["ticket"]==name and x["valid"] and 0<x["held"]<570 and not x["events"] and
          not x["competitors"] and not x["device"] and x["commands"],"bad lease "+name)
    for fname,expected in x["files"].items():
        check(digest(root/fname)==expected,"changed ticket evidence "+name)
    if pair:
        names=[c["log"] for c in x["commands"]]
        check(names in (["cycles.log","native.log"],["cycles.log","post.log"]),"unpaired timings")
    for cmd in x["commands"]:
        check(cmd["rc"]==0 and cmd["start"]>=x["take"] and cmd["end"]<=x["end"]
              and cmd["flags"].get("NB_STILL_EXACT_GUIDES")=="0"
              and cmd["flags"].get("HB_STILL_EXACT_GUIDES")=="0","bad command, clock or reuse")


def timed_evidence(out, name, job, row, identity, sigma_sha=None):
    folder=out/"tickets"/name
    lease=data(folder/"lease.json")
    check("cycles.json" in lease["files"],"missing Cycles timing receipt")
    cy=data(folder/"cycles.json")
    sampling=cycles_policy.validate(cy.get("sampling",{}),False)
    check(row["cycles_sampling"]==sampling,"timing profile mismatch")
    if job["backend"]=="native":
        check(cy["sample_range"]==[row["seed"],job["cycles"],0,job["cycles"]],
              "wrong native cap or seed")
        check(cy["denoised"] is True and cy["adaptive"] is True and cy["threshold"]==sampling["adaptive_threshold"],
              "wrong native Cycles settings")
        check(cy["transport"]==identity,"timed native controls differ from reference")
        if job["frames"]>1:
            check(identity["view"]["frame"]==row["frame"] and
                  lease["commands"][-1]["flags"].get("NB_BENCH_FRAME")==str(row["frame"]) and
                  data(folder/"native.json")["result"]["frame"]==row["frame"],
                  "mixed film frame indices")
        measured=cy
        still_parity.verify(out,name,row,inspect_ticket,sigma_sha)
    else:
        from paired_instance import check_pair
        from release_policy import camera_plan
        cycles_policy.check_project(cy["transport"],sampling,False)
        check(all(cy[k]==identity[k] for k in ("version","configured","project_device"))
              and cycles_policy.static_transport(cy["transport"])==cycles_policy.static_transport(identity["transport"]),
              "timed project controls differ from reference")
        measured,=cy["rows"]
        check("post.json" in lease["files"] and "post.log" in lease["files"],"missing post evidence")
        switches=lease["commands"][-1]["flags"]
        check(all(switches.get(k)==v for k,v in still_parity.DEFAULTS.items()),
              "wrong instance feature selection")
        post=data(folder/"post.json")
        check(measured["spp"]==job["cycles"], "wrong instance timing cap")
        timed=dict(cy["transport"],samples=measured["spp"])
        cap,guides=camera_plan(timed)
        submitted=json.loads(lease["commands"][-1]["argv"][-1])
        check(submitted["uniform"] is True and submitted["spp"]==cap and
              submitted["seed"]==row["seed"] and submitted["sampling_profile"]==timed,
              "instance and Cycles camera requests differ")
        check_pair(cy,post,cap,row["seed"],True,guides,True)
        layers=post["layer_traces"] if timed["compositor"] else {"Combined":post["trace"]}
        check(row["samples"]=={k:[f["mean"] for f in tr["adaptive"]["frames"]] for k,tr in layers.items()},
              "changed instance sample means")
        traces=layers.values()
        check(row["max_command_ms"]==still_parity.metal_max([tr["metal_commands"] for tr in traces]),
              "changed instance Metal latency")
        still_parity.oidn((folder/"post.log").read_text(errors="replace"),
                          sum(3*(1+int(x.get("denoise_ao",False))) for x in traces))
        check(post["rows"][-1]["sha"]==row["sha256"][0] and
              [x["ms"] for x in post["rows"]]==row["neo_frames"], "changed Neo film or clock")
    check(measured["ms"]==row["cycles_frames"] and measured["rgb_sha256"]==row["sha256"][1],
          "changed Cycles film or clock")


def measurement_hash(folder):
    return checksum({str(p.relative_to(folder)):digest(p) for p in sorted(folder.glob("[0-9][0-9][0-9]/*.json"))})


def reference_evidence(job,frame,out):
    """Replay a completed reference exactly the same way before caching and scoring."""
    here=out/job["id"]/f"{frame:03}"
    ref=data(here/"reference.json")
    from plan import complete
    parts=list(map(tuple,ref["samples"]))
    rounds=complete(parts,job)
    history=ref["history"]
    check(len(history)==rounds and history[-1]["full"]==ref["psnr"]["full"] and
          history[-1]["full"]["above_floor"] is True,"uncertified reference")
    stem=f"{job['id']}-{frame:03}"
    for i,step in enumerate(history):
        stats=step["full"]
        check(step["view"]==raw_pair.view_name(stem,i+1)
              and stats["values"]==history[-1]["full"]["values"]
              and stats==raw_pair.psnr_stats(stats["sse"],stats["values"]),"invalid PSNR history")
        check(step["per_arm"]==job["ref"]//2+i*min(job["ref"]//2,1024) and
              step["full"]["above_floor"] is (i==rounds-1),"invalid progressive stop")
    check(len(ref["tickets"])==len(ref["samples"])+1 and len(ref["inputs"])==len(ref["samples"]),
          "incomplete high-sample reference")
    labels=[stem+f"-ref{i:02}" for i in range(len(ref["samples"]))]
    tag=raw_pair.view_name(stem,rounds)
    check(ref["tickets"]==labels+[tag] and history[-1]["view"]==tag,"wrong reference ticket set")
    inspect_ticket(out,tag)
    view=out/"tickets"/tag
    check("linear.json" in data(view/"lease.json")["files"],"unbound reference witnesses")
    evidence=data(view/"linear.json")
    check(evidence["mean"]==ref["sha256"] and len(set(evidence["sha256"]))==2 and
          evidence["seeds"]==list(dict.fromkeys(p[0] for p in ref["samples"])) and
          evidence["block"]==raw_pair.BLOCK and len(evidence["sigma"])==64,"wrong witness binding")
    check(ref["psnr"]==raw_pair.crosscheck(here,ref["boxes"]),"wrong independent reference PSNR")
    cached=[]
    if (here/"cache.json").exists():
        cache=data(here/"cache.json")
        cached=cache["ranges"]
        check("size_bytes" not in job and cache["origin"]["revision"]==raw_cache.ORIGIN
              and len(cached)==1 and cached==ref["samples"][:1] and cache["linear"]==cache["inputs"][0],
              "mixed cached reference")
    films=[raw_cache.raw_ticket(out,label,entry,ref["transport"],job["backend"]=="instance",i<len(cached))
           for i,(label,entry) in enumerate(zip(labels,ref["samples"]))]
    check(len(set(films))==len(labels) and sorted(films)==ref["inputs"] and
          (not cached or cache["inputs"]==films[:len(cached)]),"wrong reference hashes")
    if len(films)==2:
        check(films==evidence["sha256"],"wrong independent linear samples")
    check(digest(here/"reference.png")==ref["display"],"changed mean display")
    return ref,evidence


def result(job,out,identity):
    folder=out/job["id"]
    binding=data(folder/"input.json")
    check(binding["run"]==identity and binding["job"]==checksum(job),"mixed build or input")
    if (folder/"done.json").exists():
        check(data(folder/"done.json")["measurements"]==measurement_hash(folder),"changed score evidence")
    registration=None
    if (out/"run.json").is_file():
        run=data(out/"run.json")
        check(checksum(run)==identity,"changed registered timing run")
        registration=run["registration"]
        check(registration["host"]==run["host"] and registration["role"]=="timing"
              and run["phone_check"]["registration"]==checksum(registration),
              "mixed registration and Phone witness")
    frames=job["frames"]
    sampled=quality_frames(job)
    rows=[]
    scored=[]
    anchor=None
    boxes=None
    references=[]
    totals=[]
    for frame in range(frames):
        here=folder/f"{frame:03}"
        timed_only=frame not in sampled
        if timed_only:
            check(not (here/"reference.json").exists(),"unexpected unsampled reference")
            transport=film_transport(anchor,frame)
            sigma=None
        else:
            ref,evidence=reference_evidence(job,frame,out)
            transport=ref["transport"]
            if (here/"v2.json").is_file() and data(here/"v2.json").get("imported"):
                from portable_refs import timing_identity
                check(registration,"unregistered cross-host reference")
                transport=timing_identity(transport,run["phone_check"]["devices"])
            sigma=evidence["sigma"]
            if frame==0:
                anchor=transport
            if frames>1:
                check(transport==film_transport(anchor,frame),"sampled film controls changed")
            totals.append(sum(x[3] for x in ref["samples"]))
            references.append(ref["psnr"]["full"])
            if boxes is None:
                boxes=ref["boxes"]
            check(boxes and boxes==ref["boxes"],"changed preregistered crops")
        for seed in job["seeds"]:
            row=data(here/f"seed-{seed}.json")
            key=f"{job['id']}-{frame:03}-pair{seed}"
            check(row["ticket"]==key and row["seed"]==seed and row["frame"]==frame
                  and row["fresh"] is True and row["timing_only"] is timed_only
                  and len(row["sha256"])==(2 if timed_only else 3),"unbound pair")
            inspect_ticket(out,key,True)
            if registration:
                from host_checks import check_ticket
                from memory_checks import validate as verify_memory
                rec=data(out/"tickets"/key/"lease.json")
                check_ticket(rec,registration)
                verify_memory(rec)
            timed_evidence(out,key,job,row,transport,sigma)
            for side in ("neo","cycles"):
                check(warm(row[side+"_frames"])==row[side+"_ms"],"clock mismatch")
            rows.append(row)
            if timed_only:
                check(not {"linear","passed","neo","cycles","temporal","reference_ok","display",
                           "source_match","source_verdict","crops"}.intersection(row),
                      "timing frame claims quality")
                continue
            check(row["sha256"][-1]==ref["sha256"] and boxes==[r["box"] for r in row["crops"]],
                  "unbound quality evidence")
            check(row["reference_ok"] is references[-1]["above_floor"],"wrong raw reference gate")
            check(row["linear"]==passes(row["neo"],row["cycles"]),"linear gate changed")
            inspect_ticket(out,key+"-display")
            for f in [f"neo-{seed}.png",f"cycles-{seed}.png","reference.png",f"detail-{seed}.png"]:
                check(digest(here/f)==row["display"][f],"changed evidence")
            check(row["display"]["reference.png"]==ref["display"],"different reference")
            if frames>1:
                timing=row["temporal"]
                prior=sampled[sampled.index(frame)-1] if frame else None
                check(timing["previous_sample"]==prior and
                      timing["interval_frames"]==(frame-prior if frame else None)
                      and timing["passed"]==all(n<=c for n,c in timing["errors"].values()),
                      "wrong sampled temporal evidence")
            check(qualifies(row,frames>1)==row["passed"],"score mismatch")
            scored.append(row)
    # Timing covers the full timeline. Quality denominators never include unchecked frames.
    check(len(scored)==len(sampled)*len(job["seeds"]) and len(rows)==frames*len(job["seeds"]),
          "incomplete timing or quality coverage")
    outrow=dict(pairs=len(rows),timed_frames=frames,quality_frames=list(sampled),quality_pairs=len(scored),
                passed_pairs=sum(r["passed"] for r in scored),
                linear=sum(r["linear"] for r in scored),
                boxes=sum(len(r["crops"]) for r in scored),
                joint=sum(c["passed"] for r in scored for c in r["crops"]))
    outrow.update(ref_spp=min(totals),ref_spp_max=max(totals),ref_spp_frames=totals,ref_min_db=min((x["db"] for x in references if x["db"] is not None),default=None),
                  ref_failed=sum(not x["above_floor"] for x in references),max_command_ms=max(r["max_command_ms"] for r in rows))
    if job["backend"]=="native":
        verdicts=[r["source_verdict"] for r in scored]
        outrow["source_verdicts"]={s:verdicts.count(s) for s in sorted(set(verdicts))}
        outrow["verified_metallib_pairs"]=sum(v in ("exact","noise-bounded") for v in verdicts)
        outrow["source_only_pairs"]=sum(r["source_match"] is None for r in scored)
    for side in ("neo","cycles"):
        outrow[side+"_first"]=median(r[side+"_frames"][0] for r in rows if r["frame"]==0)
        outrow[side+"_hot"]=sum(median(r[side+"_ms"] for r in rows if r["frame"]==f) for f in range(frames))
    visual=True
    if job.get("visual_review"):
        review=folder/"review.json"
        outrow["review_key"]=checksum([identity,[r["display"] for r in rows]])
        doc=data(review) if review.exists() else {}
        visual=doc.get("key")==outrow["review_key"] and all(doc.get(k) is True for k in
                                                            ("interior","right_rim","reflection"))
    stable=all(r["stable_camera"] for r in rows if r["timing_only"])
    command_ok=all(0<r["max_command_ms"]<100 for r in rows)
    quality=all(r["passed"] for r in scored) and visual and stable and command_ok
    reasons=[]
    if outrow["ref_failed"]:
        reasons.append("raw PSNR <= 40 dB")
    if not command_ok:
        reasons.append("Metal command >= 100 ms" if outrow["max_command_ms"]>=100 else "missing Metal command")
    if not stable:
        reasons.append("unstable timing-only camera")
    reasons.extend(v for v in ("histogram-mismatch","out-of-noise") if v in outrow.get("source_verdicts",{}))
    if not all(r["linear"] for r in scored):
        reasons.append("linear")
    if outrow["joint"]!=outrow["boxes"]:
        reasons.append("detail")
    if any(not r.get("temporal",{}).get("passed",True) for r in scored):
        reasons.append("motion")
    if not visual:
        reasons.append("pending visual review")
    check(bool(reasons)!=quality,"inconsistent rejection evidence")
    outrow.update(quality=quality,visual=visual,ratio=None,reason=", ".join(reasons) or "ok")
    if quality:
        outrow["ratio"]=outrow["cycles_hot"]/outrow["neo_hot"]
    return outrow
