"""Pair a new probe with immutable Cycles and baseline films, including relocated HDR inputs."""
import argparse
import json
from pathlib import Path
import shutil

from paired import collect, digest, prepare, render_batch, run


def read(path):
    return json.loads(path.read_text())


def copy_file(src, dst):
    if dst.exists():
        raise FileExistsError(dst)
    # No subsequent writes to the imported films. Copy metadata files so that
    # a new score or manifest can never invalidate the source archive.
    if src.suffix==".f32":
        try:
            dst.hardlink_to(src)
            return
        except OSError:
            pass
    shutil.copyfile(src,dst)


def import_pair(src, dst, before="split"):
    """Rebuild the plan; byte-for-byte inputs except the absolute HDR folder."""
    src=src.resolve()
    dst=dst.resolve()
    if dst.exists():
        raise FileExistsError(dst)
    recipes=read(src/"recipes.json")
    previous=read(src/"plan.json")
    prepare(dst,recipes)
    new=read(dst/"plan.json")
    for name, case in previous["cases"].items():
        hdr=case["world"].get("hdri_path")
        if hdr:
            if not Path(hdr).is_absolute() or digest(src/Path(hdr).name)!=digest(dst/Path(hdr).name):
                raise ValueError("HDRI changed")
            case["world"]["hdri_path"]=str(dst/Path(hdr).name)
    if previous!=new:
        raise ValueError(f"plan changed {src}")
    (dst/before).mkdir()
    for file in ("reference.sha","actual.json","done"):
        if (src/file).exists():
            copy_file(src/file,dst/file)
    for file in ("source.json","run.log","data.jsonl","scores.json"):
        copy_file(src/before/file,dst/before/file)
    for stem in new["cases"]:
        for folder in (Path("."),Path(before)):
            file=folder/(stem+".f32")
            copy_file(src/file,dst/file)
    (dst/"import.json").write_text(json.dumps(dict(plan=digest(src/"plan.json"),
            recipes=digest(src/"recipes.json"),baseline=digest(src/before/"scores.json"))))
    return dst


def repeat(paths, after, before="split", check=False):
    groups=[]
    for folder in paths:
        inputs=read(folder/"recipes.json")
        groups.append((folder,inputs))
        if not (folder/before/"scores.json").exists():
            raise ValueError(f"incomplete reference {folder}")
    if not check:
        with render_batch() as batch:
            for folder,_ in groups:
                if not (folder/after/"scores.json").exists():
                    run(folder,[after],cycles=False,batch=batch)
    for folder,inputs in groups:
        for b in [before,after]:
            stored=folder/b/"scores.json"
            scores=collect(folder,inputs,b,save=False,relocated=check)
            if stored.exists():
                if scores!=read(stored):
                    raise ValueError(f"mismatched {stored}")
            elif check or b==before:
                raise ValueError(f"missing {stored}")
            else:
                stored.write_text(json.dumps(scores,allow_nan=False,indent=1))
            passed=[k for k,v in scores.items() if v["passed"] and v["spatial_passed"]]
            print(folder,b,len(inputs),"pass",len(passed),flush=True)
            for k in ["glass_front","glass_back","r7993","r9768","r311","r343"]:
                if k in scores:
                    s=scores[k]
                    print(k,round(s["delta_pct"],4),round(s["nrmse_pct"],4),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs="+")
    p.add_argument("--out",type=Path,help="import one fresh copy under out per named source")
    p.add_argument("--before",default="split")
    p.add_argument("--after",required=True)
    p.add_argument("--check",action="store_true")
    p.add_argument("--batch",type=int,default=1,help="maximum shards rendered per lease")
    args=p.parse_args()
    if args.batch<=0 or args.before==args.after or (args.check and args.out):
        p.error("invalid batch, probe or relocation")
    for start in range(0,len(args.paths),args.batch):
        paths=args.paths[start:start+args.batch]
        if args.out:
            paths=[import_pair(src,args.out/src.name,args.before) for src in paths]
        repeat(paths,args.after,args.before,args.check)
