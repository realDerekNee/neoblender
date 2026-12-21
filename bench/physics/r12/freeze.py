"""Pin the requested renderer and material capture sources without checking out the full repository."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess as sp
import sys

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/"r11"
sys.path.insert(0,str(PREV))
from drive import ROOT,STAGE,Run,git,dump,sha,footprint,lease

FROZEN="556902f7f6995a235da414600b6c153308e971a6"
PROD="5603fd1edb9ee3cc39499d24c6b62b6f155e446a"
LATER="9c420492"
D=HERE/"measurements"
WORK=STAGE/FROZEN[:12]
INPUT=WORK/"inputs"
PORT="76a305d3a87d1e455ab196dcfd1eb6aea66832396014c95d3d06aef56269704b"


def read_git(*args):
    return sp.check_output(["git",*args],cwd=ROOT)


def stage_tree(name,revision):
    dest=INPUT/name
    paths=[p for p in git("ls-tree","-r","--name-only",revision,"--","bench/production").splitlines()
           if p.endswith(".py")]
    paths+=["interop/web/portal.py"]
    for p in paths:
        path=dest/p
        path.parent.mkdir(parents=True,exist_ok=True)
        blob=read_git("show",revision+":"+p)
        if path.exists(): assert path.read_bytes()==blob
        else: path.write_bytes(blob)
    return {p:sha(dest/p) for p in paths}


def prepare():
    D.mkdir(exist_ok=True)
    footprint()
    run=Run(FROZEN)
    manifest=run.valid()
    assert git("log","-1","--format=%s",FROZEN).startswith("FREEZE ")
    later=git("rev-parse",LATER)
    assert git("rev-parse",later+"^1")==FROZEN
    confirmed={n:git("show",later+":reports/renderer-integrated/r14/"+n) for n in ["freeze.txt","revision.txt"]}
    assert set(confirmed.values())=={FROZEN}
    for other in ("5af3ee1b","ba3f65a0"):
        assert not git("diff","--name-only",other,FROZEN,"--",*list(manifest["objects"]),"bench/production","interop/web/portal.py")
    assert not git("diff","--name-only",FROZEN,later,"--","crates","bench/production","Cargo.lock","Cargo.toml")
    included={n:sp.run(["git","merge-base","--is-ancestor",n,FROZEN],cwd=ROOT).returncode==0
              for n in ("384096c2","4716e3ce","4c57f2b1","1f3bc3aa","ab3feae5","5af3ee1b","5603fd1e","ae4b13f9")}
    files={k:stage_tree(k,rev) for k,rev in [("stock",FROZEN),("next",PROD)]}
    # Restrict this comparison to the exporter. No diagnostic file is put in the build inputs.
    patch=read_git("show","e8c77394:bench/first_frame/ports/integrated-film.patch")
    patch+=read_git("diff","acf0ff2e","ae4b13f9","--","bench/production/materials.py")
    assert hashlib.sha256(patch).hexdigest()==PORT
    ff=INPUT/"sockets"
    if not ff.exists():
        shutil.copytree(INPUT/"stock",ff)
        sp.run(["git","init","-q"],cwd=ff,check=True)
        sp.run(["git","apply","--include=bench/production/*.py"],cwd=ff,check=True,input=patch)
    sp.run(["git","apply","--reverse","--check","--include=bench/production/*.py"],cwd=ff,check=True,input=patch)
    files["sockets"]={p:sha(ff/p) for p in files["stock"]}
    changed=sorted(p for p in files["stock"] if files["stock"][p]!=files["sockets"][p])
    assert changed==["bench/production/"+name+".py" for name in ("capture","cycles","materials")]
    dump(D/"source.json",dict(commit=FROZEN,verification_commit=later,confirmation=confirmed,
        parent=git("rev-parse",FROZEN+"^1"),committed=git("show","-s","--format=%cI",FROZEN),
        title=manifest["subject"],included=included,production_candidate=PROD,
        production_tree=git("rev-parse",FROZEN+":bench/production"),first_frame_patch=PORT,
        first_frame_capture_delta=changed,capture_scripts=files))
    shutil.copyfile(run.record,D/"build.json")
    print("pinned",FROZEN,len(files["stock"]),len(files["next"]),changed)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    prepare()
