"""Explicit read-only transfer of raw reference pairs. No renderer or timing cache crosses hosts."""
from copy import copy
import fcntl
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from PIL import Image

from engine import Frame
from plan import check, checksum, data, digest, quality_frames, write
from reference_cache import Entry, IMAGES
import host_checks
import raw_pair
import references
from reuse_r27 import R27

MOVABLE=("machine","os","chip")
PHONE="phone_dark"


def validate_keys(expected, actual):
    """Preserve the original fingerprint schema including the historic 'studio' field."""
    source=actual["studio"]
    check(all(isinstance(source.get(k),str) and source[k].strip() for k in MOVABLE),
          "source host missing from reference")
    local=dict(source,**{k:expected["studio"][k] for k in MOVABLE})
    check(checksum(dict(actual,studio=local))==checksum(expected),
          "reference incompatibility outside machine/os/chip")
    return source


def regular(root, relative):
    p=root/relative
    check(p.is_file() and p.resolve()==p.absolute() and p.resolve().is_relative_to(root.resolve()),
          "missing or unsafe cache file: "+str(relative))
    return p


def inventory(entry, meta):
    """Collect only the sealed dependency closure. Ignore scratch and abandoned attempts."""
    base=entry.folder.relative_to(entry.path)
    files=[Path("pair.npz"),base/"reference.json",*(base/f for f in IMAGES)]
    if (entry.folder/"cache.json").exists():
        files.append(base/"cache.json")
    doc=data(regular(entry.path,base/"reference.json"))
    label=entry.folder.parent.name+"-"+entry.folder.name
    for tag in doc["tickets"]:
        check(re.fullmatch(re.escape(label)+r"-(ref[0-9]+|view[0-9]*)",tag),"unsafe reference ticket")
        files.append(Path("tickets")/tag/"lease.json")
    check(set(meta["files"])=={str(p) for p in files},"incomplete or extra manifest evidence")
    inventory=dict(meta["files"])
    for rel in files:
        p=regular(entry.path,rel)
        check(digest(p)==inventory[str(rel)],"bad reference file: "+str(rel))
        if p.name=="lease.json":
            lease=data(p)
            check(lease["ticket"]==p.parent.name,"wrong ticket name")
            for leaf,sha in lease["files"].items():
                check(leaf==Path(leaf).name and leaf!="lease.json" and leaf.endswith((".json",".log")),
                      "unsafe ticket evidence path")
                key=rel.parent/leaf
                check(digest(regular(entry.path,key))==sha,"bad ticket file: "+str(key))
                inventory[str(key)]=sha
    return inventory


def validate_import(entry, meta):
    original=regular(entry.path,"source-manifest.json")
    source=data(original)
    host=validate_keys(entry.keys,source["keys"])
    check(set(source)=={"revision","created","keys","files"} and
          meta==dict(source,keys=entry.keys,imported=dict(source_key=checksum(source["keys"]),
                    source_host=host,source_manifest=digest(original))),
          "import receipt or original reference changed")
    inventory(entry,meta)


def timing_identity(identity,devices):
    """Map only hardware names to devices proven by the independent local Phone receipt."""
    t=identity.get("transport",identity)
    check(t["backend"]=="GPU" and t["rt"]=="ON" and t["devices"] and devices
          and all(isinstance(s,str) and s and s!="CPU" for s in devices),"expected Metal devices")
    updated=dict(t,devices=devices)
    return dict(identity,transport=updated) if "transport" in identity else updated


def transfer(root, entry, ctx, pin=None):
    """Import one entry atomically. The source and its original key never change."""
    check(root.is_dir(),"missing source cache")
    prefix=root/entry.path.parent.relative_to(entry.path.parents[3])
    check(not prefix.is_symlink() and prefix.resolve()==prefix.absolute(),"unsafe reference root")
    paths=[p for p in prefix.glob("*/manifest.json") if re.fullmatch("[0-9a-f]{64}",p.parent.name)]
    if pin is not None:
        check(not paths or any(p.parent.name==pin for p in paths),"no matching pinned Studio key "+ctx.label)
        paths=[p for p in paths if p.parent.name==pin]
    if not paths:
        return None
    check(len(paths)==1,"ambiguous source cache: "+ctx.label)
    path,=paths
    original=regular(root,path.relative_to(root))
    sha=digest(original)
    meta=data(original)
    check(set(meta)=={"revision","created","keys","files"},"expected original, not re-exported reference")
    host=validate_keys(entry.keys,meta["keys"])
    key=checksum(meta["keys"])
    source=Entry(root,ctx,host)
    check(key==source.key==path.parent.name and source.manifest==original,"unbound source key")
    check(host["machine"]!=entry.keys["studio"]["machine"],"cross-host import needs a different source")
    receipt=dict(source_host=host,source_key=key,source_manifest=sha)
    files=inventory(source,meta)
    candidate=dict(meta,keys=entry.keys,imported=receipt)
    if entry.manifest.exists():
        check(data(entry.manifest)==candidate,"different destination exists, refusing to overwrite")
        entry.load(ctx,data(entry.folder/"reference.json")["boxes"])
    else:
        check(not entry.path.exists(),"existing partial destination")
        dest=entry.path.parent
        dest.mkdir(parents=True,exist_ok=True)
        check(dest.resolve()==dest.absolute(),"symlink in destination path")
        with tempfile.TemporaryDirectory(dir=dest,prefix=".receiving-") as tmp:
            stage=Entry(Path(tmp),ctx,entry.keys["studio"])
            stage.path.mkdir(parents=True)
            for rel,wanted in files.items():
                p=stage.path/rel
                p.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(regular(source.path,rel),p)
                check(digest(p)==wanted,"reference changed during transfer")
            shutil.copyfile(original,stage.path/"source-manifest.json")
            write(stage.manifest,candidate)
            # Rebuild the two means, witness hashes, noise envelope, sample
            # schedule and strict 40 dB decision from the transferred files.
            stage.load(ctx,data(stage.folder/"reference.json")["boxes"])
            check(digest(original)==sha and not entry.path.exists(),"cache changed during import")
            stage.path.rename(entry.path)
    return dict(label=ctx.label,local_key=entry.key,**receipt)


def context(options,job,frame=0):
    return Frame(job,frame,options.output,options.output,None,options.blender,options.assets)


def import_entries(options,plan,host):
    root=options.from_cache.resolve(strict=True)
    cache=options.reference_cache.resolve()
    check(not root.is_relative_to(cache) and not cache.is_relative_to(root),
          "source and destination caches must be separate")
    jobs=references.selected(plan,options.only)
    pins=None
    if options.source_keys:
        pins=data(options.source_keys)["shared"]
        names={f"{job['id']}-{i:03}" for job in plan["development"] for i in quality_frames(job)}
        check(set(pins)==names and len(pins)==32 and
              all(re.fullmatch("[a-f0-9]{64}",k) for k in pins.values()),"expected 32 original keys")
    cache.mkdir(parents=True,exist_ok=True)
    with (cache/".generator").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        imported=[]
        for job in jobs:
            for index in quality_frames(job):
                ctx=context(options,job,index)
                entry=Entry(cache,ctx,host)
                row=transfer(root,entry,ctx,pins[ctx.label] if pins else None)
                if row:
                    imported.append(row)
                    print("IMPORTED",row["label"],row["source_key"],"->",entry.key,flush=True)
                else:
                    print("待参考",ctx.label,flush=True)
        check(imported,"no complete reference entries to import")
        write(cache/("import-"+checksum(imported)+".json"),dict(entries=imported))
        print("VERIFIED IMPORTS",len(imported))


def phone_inputs(options,plan,revision,registration):
    job,=references.selected(plan,[PHONE])
    host=registration["host"]
    ctx=context(options,job)
    imported=Entry(options.reference_cache,ctx,host)
    check(imported.manifest.is_file(),"import Phone first")
    src=data(imported.manifest).get("imported")
    check(src and src["source_host"]["machine"]!=host["machine"],"Phone must come from another machine")
    # One isolated, restartable local render per freeze and registration.
    local=copy(options)
    local.registration=registration
    local.reference_cache=options.reference_cache/".phone-check"/checksum([revision,registration])
    local.only=[PHONE]
    local.stills_only=False
    local.max_rounds=None
    return ctx,imported,local,Entry(local.reference_cache,ctx,host)


def compare_phone(ctx, imported, generated, revision, registration):
    images=[]
    witnesses=[]
    foreign=None
    for item in (imported,generated):
        meta=data(item.manifest)
        doc=item.load(copy(ctx),data(item.folder/"reference.json")["boxes"])
        if item is generated:
            check("imported" not in meta and not (item.folder/"cache.json").exists()
                  and meta["revision"]==revision,"Phone needs an independent local render")
            for tag in doc["tickets"]:
                lease=data(item.tickets/tag/"lease.json")
                host_checks.check_ticket(lease,registration)
            check(doc["transport"]==timing_identity(foreign,doc["transport"]["devices"]),
                  "Phone reference controls changed in transit")
        else:
            foreign=doc["transport"]
        with Image.open(item.folder/"reference.png") as image:
            images.append(np.array(image))
        witnesses.append(dict(key=item.key,manifest=digest(item.manifest),display=doc["display"],
                              dual=doc["psnr"]["full"],linear=doc["sha256"]))
        if item is imported:
            witnesses[-1].update(meta["imported"])
    devices=doc["transport"]["devices"]
    check(devices and all(isinstance(s,str) and s and s!="CPU" for s in devices),
          "local Phone did not use Metal")
    return dict(revision=revision,registration=checksum(registration),devices=devices,
                domain="scene-display-rgb8",imported=witnesses[0],local=witnesses[1],
                comparison=raw_pair.display_psnr(*images))


def validate_gate(proof,registration):
    check(proof["revision"]==registration["revision"] and proof["registration"]==checksum(registration)
          and registration["role"]=="timing" and proof["domain"]=="scene-display-rgb8"
          and proof["imported"]["source_host"]["machine"]!=registration["host"]["machine"]
          and proof["imported"]["key"]==proof["local"]["key"] and proof["devices"],
          "invalid Phone provenance")
    for stats in (proof["imported"]["dual"],proof["local"]["dual"],proof["comparison"]):
        check(stats==raw_pair.psnr_stats(stats["sse"],stats["values"]) and stats["above_floor"]
              and stats["values"]==proof["comparison"]["values"],"invalid Phone PSNR witness")


def phone_gate(options,plan,revision,registration,generate):
    ctx,imported,local,generated=phone_inputs(options,plan,revision,registration)
    path=local.reference_cache/"phone-check.json"
    # Timing is new. A previously verified reference need not be rendered again.
    # The original timing role, host, OS, queue, device, Blender path and OIDN
    # must all match. Recompute all three PSNR checks and verify every old ticket.
    old_reg=dict(registration,revision=R27)
    old_path=options.reference_cache/".phone-check"/checksum([R27,old_reg])/"phone-check.json"
    if revision!=R27 and old_path.exists():
        check(generate or path.is_file(),"run phone-check before scoring")
        _,_,_,old_entry=phone_inputs(options,plan,R27,old_reg)
        old=compare_phone(ctx,imported,old_entry,R27,old_reg)
        validate_gate(old,old_reg)
        check(data(old_path)==old,"R27 Phone witness changed")
        proof=dict(old,revision=revision,registration=checksum(registration),
                   verified_from=dict(revision=R27,registration=checksum(old_reg),sha256=digest(old_path)))
        validate_gate(proof,registration)
        if path.exists():
            check(data(path)==proof,"Phone witnesses or comparison changed")
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            write(path,proof)
        print("Phone rechecked from R27",proof["comparison"],path,flush=True)
        return proof
    if generate and not path.exists():
        # Validate the imported pair *before* spending a single GPU ticket.
        imported.load(ctx,data(imported.folder/"reference.json")["boxes"])
        references.generate(local,plan,revision,registration["host"])
    else:
        check(path.is_file(),"run phone-check on the registered timing host before scoring")
    proof=compare_phone(context(options,ctx.job),imported,generated,revision,registration)
    if path.exists():
        check(data(path)==proof,"Phone witnesses or comparison changed")
    else:
        write(path,proof)
    print("Phone",proof["comparison"],path,flush=True)
    check(proof["comparison"]["above_floor"],"STOP: independent Phone PSNR <= 40 dB, notify DK")
    validate_gate(proof,registration)
    return proof


def phone_check(options,plan,revision,registration):
    return phone_gate(options,plan,revision,registration,True)


def require_phone(options,plan,revision,registration):
    return phone_gate(options,plan,revision,registration,False)
