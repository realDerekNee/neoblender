"""Read validated raw reference films only. No legacy timings, denoised pixels or box decisions."""
import hashlib
import shutil
from pathlib import Path

import numpy as np

from plan import HERE, ROOT, VERSION, check, checksum, data, digest, samples, write
import cycles_policy

DEFAULT = Path("/Users/derek/Documents/.neoblender-context/cycles-references-v1")
ORIGIN = "028641c35c841e794cd58a94bfdc1b9d4212fd9b"
# Only these Studio workers produced the audited, full-frame raw v1 receipts.
BLENDER_JOB = "b0afd63ecc3ebef9f03ac6f9106bda74d3414edb46fa6059434f30d35fe6737a"
PROJECT = "1d698bc5c2e0fa58ef56cd5c333add19853c8161021ed65e2ef8e7cdafbed234"
POLICY = "1d878cdd218fea36208d51280024effbdaada8b1c5ef6b43ce3a6deaeb2c7f81"
DISPLAY = "8e61f8b88d2223b41ae2e3b06fc70b207b1e908e90236d2eae34b0ba7b362593"


def fingerprints(ctx, studio):
    job = ctx.job
    if "size_bytes" in job:
        return
    ranges = [list(x) for x in samples(job)]
    cfg = {k:v for k,v in ctx.cfg.items() if k not in ("scratch","blend","ir")}
    assets = data(HERE/"assets.json")
    scripts = {"bench/unified/blender_job.py": BLENDER_JOB}
    if ctx.instance:
        prefix = "/".join(job["source"].split("/")[:2])+"/"
        inputs = {k:v for k,v in assets.items() if k.startswith(prefix)}
        scripts.update({"bench/huge/project.py": PROJECT,"bench/integrated/release_policy.py": POLICY})
    elif job["frames"] > 1 and "ir" in job and ranges[0] == [587,256,0,256]:
        # Only the first independent film was present. Never split a previously averaged film.
        ranges = ranges[:1]
        inputs = {job["ir"]: assets[job["ir"]]}
        cfg.update(threshold=0,denoise=True)  # v1 job metadata, not the raw render flags
        scripts.update({k:v for k,v in data(ROOT/"KIT.json")["sha256"].items()
                        if k.startswith("neoblender_bridge/") and k.endswith(".py")})
    else:
        return
    check(inputs and studio["version"]==VERSION,"missing inputs or wrong Blender build")
    keys = dict(schema=1,scene=job["id"],frame=ctx.frame,settings=cfg,inputs=inputs,
                blender={k:studio[k] for k in ("version","blender","oidn")},
                scripts=scripts,backend=job["backend"],ranges=ranges,
                reference="Metal RT, non-adaptive, no denoise, weighted linear mean")
    yield keys
    if ctx.instance:
        # R22 also had a display-only adapter for a border spanning the entire frame.
        yield dict(keys,scripts={**scripts,"studio/display_full_frame.py":DISPLAY})


def raw_receipt(row, entry, identity, instance, legacy):
    """Both cache import and score replay reject a timed, partial or processed reference."""
    t = row["transport"]
    check(t["backend"]=="GPU" and t["rt"]=="ON" and t["devices"],"non-Metal reference")
    if legacy:
        check("sampling" not in row,"unexpected legacy sampling record")
    else:
        sampling=cycles_policy.validate(row.get("sampling",{}),True)
        check(sampling["use_sample_subset"] is (entry[3]!=entry[1]),"reference subset receipt mismatch")
    if instance:
        check(row["version"]==VERSION and row["blender"]=="5.3.0" and row["persistent"]
              and {k:row[k] for k in ("version","configured","project_device","transport")}==identity
              and all(t[k] is False for k in ("use_sample_subset","use_denoising","use_adaptive_sampling")),
              "different or processed instance reference")
        r,=row["rows"]
        check([r["seed"],r["spp"],0,r["spp"]]==list(entry),"wrong reference range")
    else:
        check(t==identity and t["persistent"] and row["sample_range"]==list(entry),"native reference drift")
        check(row["denoised"] is False and row["adaptive"] is False and row["threshold"] is None,
              "processed native reference")
        r=row
    check(len(r["ms"])==1 and 0<r["ms"][0]<float("inf"),"not a single reference")
    return r["rgb_sha256"]


def raw_ticket(root, name, *args):
    from quality import inspect_ticket
    inspect_ticket(root,name)
    path=root/"tickets"/name
    lease=data(path/"lease.json")
    check([x["log"] for x in lease["commands"]]==["cycles.log"] and "cycles.json" in lease["files"],
          "unexpected reference command")
    return raw_receipt(data(path/"cycles.json"),*args)


def restore(ctx, studio, root=DEFAULT, *, require_separate=False):
    # Registered generators must produce every arm locally. Importing legacy
    # first blocks behind the Phone cross-check would invalidate independence.
    if getattr(getattr(ctx,"queue",None),"registration",None):
        return None
    if not studio or "size_bytes" in ctx.job or not root.is_dir():
        return None
    parent=root/ctx.job["id"]/("5.3.0-"+VERSION)/f"{ctx.frame:03}"
    if not parent.is_dir():
        return None
    for keys in fingerprints(ctx,studio):
        path=parent/checksum(keys)
        # v1 contains only a weighted mean. A two-seed mean is not
        # sufficient to reconstruct two independent PSNR witnesses.
        if require_separate and len(keys["ranges"]) != 1:
            continue
        if path.exists():
            return read_entry(ctx,keys,path)
    return None


def read_entry(ctx, keys, path):
    meta=data(path/"manifest.json")
    check(meta["origin"]["revision"]==ORIGIN and checksum(meta["keys"])==checksum(keys),
          "wrong reference origin or fingerprint")
    files={}
    for p in path.rglob("*"):
        check(not p.is_symlink(),"linked raw cache file")
        if p.is_file() and p!=path/"manifest.json":
            files[str(p.relative_to(path))]=digest(p)
    check(meta["files"]==files,"damaged reference cache")
    ref=data(path/"reference.json")
    parts=[tuple(x) for x in keys["ranges"]]
    names=[ctx.label+f"-ref{i:02}" for i in range(len(parts))]
    check(parts and parts==samples(ctx.job)[:len(parts)] and ref["samples"]==keys["ranges"]
          and ref["tickets"]==names+[ctx.label+"-view"] and ref["display"]==files["reference.png"],
          "unmatched raw sample set")
    hashes=[raw_ticket(path,name,entry,ref["transport"],ctx.instance,True)
            for name,entry in zip(names,parts)]
    check(sorted(hashes)==ref["inputs"] and len(set(hashes))==len(parts),"invalid raw hashes")
    ctx.bind_transport(ref["transport"])
    mean=np.load(path/"mean.npy",allow_pickle=False)
    check(mean.shape==ctx.shape and mean.dtype in (np.float32,np.float64) and np.isfinite(mean).all()
          and hashlib.sha256(mean.astype("<f4").tobytes()).hexdigest()==ref["sha256"]
          and (len(parts)>1 or ref["sha256"]==hashes[0]),"wrong cached linear film")
    for name in names:
        shutil.copytree(path/"tickets"/name,ctx.out.parents[1]/"tickets"/name)
    ctx.reference_tickets.extend(names)
    write(ctx.out/"cache.json",dict(action="reused-raw",origin=meta["origin"],key=checksum(keys),
                                   manifest=digest(path/"manifest.json"),ranges=keys["ranges"],
                                   linear=ref["sha256"],inputs=hashes))
    print("REFERENCE reused raw",ctx.label,len(parts),flush=True)
    return parts,set(hashes),mean.astype(np.float64)*sum(x[3] for x in parts)
