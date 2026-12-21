"""Validate the exact seven commits in the portable bundle and their source trees."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess as sp

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREV=HERE.parent/"r12/measurements"
D=HERE/"measurements"
F="556902f7f6995a235da414600b6c153308e971a6"
H="e26e840a11b218a58f54018e180b7b4fcf157e05"
SERIES="audit/physics-r13-seven"
BUNDLE=HERE/"ports/seven.bundle"
LABELS=["freeze","normal","glass","lamp_uv","blue","walk","exposure","scalar"]


def git(*args):
    return sp.check_output(["git",*args],cwd=ROOT)


def rev(name):
    return git("rev-parse",name).decode().strip()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source():
    assert git("bundle","list-heads",str(BUNDLE)).decode().split()==[H,"refs/heads/"+SERIES]
    sp.run(["git","bundle","verify",str(BUNDLE)],cwd=ROOT,check=True,stdout=sp.PIPE,stderr=sp.PIPE)
    seq=[F]+git("rev-list","--reverse",F+".."+H).decode().split()
    assert len(seq)==8 and seq[-1]==H
    guide=list(csv.DictReader((PREV/"r30-revision-map.csv").open()))
    original=[r["delivered_candidate"] for r in guide]
    film=git("show","f7e05cc4:bench/first_frame/ports/integrated-film.patch")
    scalar=git("diff","acf0ff2e","ae4b13f9","--","bench/production/materials.py")
    handoff=json.loads((PREV/"source.json").read_text())
    assert sha(film+scalar)==handoff["first_frame_patch"]
    steps=[]
    for i,commit in enumerate(seq):
        get=lambda k:rev(commit+":"+k)
        changes=[]
        if i:
            prev=seq[i-1]
            assert rev(commit+"^1")==prev and len(git("show","-s","--format=%P",commit).split())==1
            changes=git("diff","--name-only",prev,commit).decode().splitlines()
            assert changes and all(f.startswith(("crates/neoblender-render/","bench/production/")) for f in changes)
        if i<=5:
            other=original[i]
            assert all(get(k)==rev(other+":"+k) for k in ("crates","Cargo.toml","Cargo.lock","bench/production"))
        else:
            other=rev("e8c77394" if i==6 else "ae4b13f9")
            assert get("crates/neoblender-render/src")==steps[5]["src"]
            assert set(changes)==({"bench/production/capture.py","bench/production/cycles.py",
                   "crates/neoblender-render/examples/production.rs","crates/neoblender-render/examples/production/film.rs"}
                   if i==6 else {"bench/production/materials.py"})
        steps.append(dict(step=i,name=LABELS[i],commit=commit,compare_with=other,
             crates=get("crates"),src=get("crates/neoblender-render/src"),
             capture=get("bench/production"),production=get("crates/neoblender-render/examples/production.rs"),
             shader=get("crates/neoblender-render/src/metal_pt.metal"),files=changes))
    assert steps[6]["crates"]==steps[7]["crates"]
    data=dict(base=F,head=H,steps=steps,bundle=sha(BUNDLE.read_bytes()),film=sha(film),
              scalar=sha(scalar),first_frame_patch=sha(film+scalar))
    (D/"source.json").write_text(json.dumps(data,indent=2)+"\n")
    print(" -> ".join(c[:8] for c in seq))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    source()
