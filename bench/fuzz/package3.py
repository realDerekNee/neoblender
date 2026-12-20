"""Bundle paired raw means, original settings and per-seed evidence, then verify by read-back."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def files(base, product_only=False):
    trees = ("product",) if product_only else (
        "retry","fog","product","early","ports","asprobe","confirm","scale","transfer")
    for name in trees:
        root = base/name
        if not root.is_dir():
            raise ValueError(f"missing {root}")
        for item in sorted(root.rglob("*")):
            if not item.is_file():
                continue
            if any(p.startswith("cycles-") for p in item.parts):
                # The verified worker union is already in actual.json and plan.json.
                continue
            if item.suffix in (".json",".jsonl",".f32",".hdr",".sha") or item.name == "run.log":
                yield item
    if product_only:
        for log in sorted(base.glob("*.log")):
            yield log
        return
    for file in ("test-guard.log","cpu-after.log","compile6.log","parallel.log",
                 "product.log","ports.log","fog.log","early.log","diagfix.log","scale.log",
                 "after-scale.log","transfer.log","r5-tests.log","test-scaled.log"):
        yield base/file


def archive(base, dest, product_only=False):
    digest = lambda content:hashlib.sha256(content).hexdigest()
    partial = dest.with_suffix(".part")
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    leaves = {}
    with ZipFile(partial, "x", ZIP_DEFLATED, compresslevel=3,allowZip64=True) as z:
        for p in files(base, product_only):
            name=p.relative_to(base).as_posix()
            data=p.read_bytes()
            if name in leaves or (p.suffix==".f32" and not data):
                raise ValueError(name)
            leaves[name]=digest(data)
            z.writestr(name,data)
        z.writestr("SHA256SUMS","".join(f"{h}  {k}\n" for k,h in leaves.items()))
    with ZipFile(partial) as z:
        if len(z.namelist())!=len(leaves)+1:
            raise ValueError("incomplete archive")
        for k,h in leaves.items():
            if digest(z.read(k))!=h:
                raise ValueError(k)
    partial.rename(dest)
    with dest.open("rb") as f:
        total=hashlib.file_digest(f,"sha256").hexdigest()
    dest.with_name(dest.name+".sha256").write_text(f"{total}  {dest.name}\n")
    print(len(leaves),"verified entries,",sum(k.endswith(".f32") for k in leaves),"RGB files",total)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--product-only",action="store_true")
    a=p.parse_args()
    archive(a.base,a.dest,a.product_only)
