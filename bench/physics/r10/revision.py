"""Compare only render sources and the compiler's scene fixtures, no benchmark inputs."""
from project import ROOT, OUT, REV
import json
import subprocess as sp


def git(*args):
    return sp.check_output(["git",*args],cwd=ROOT,text=True).strip()


def record(revision):
    keys=("crates","Cargo.lock","Cargo.toml","bench/core/dial.nb","bench/core/panels.nb",
          "bench/core/precision.nb","bench/core/precision_m.nb","bench/scenes/q02_caustics.nb")
    obj=git("rev-parse",revision,*[revision+":"+f for f in keys]).splitlines()
    return dict(revision=obj[0],objects=dict(zip(keys,obj[1:],strict=True)))


if __name__=="__main__":
    path=OUT/"integrated-refs.json"
    allrefs=json.loads(path.read_text()) if path.exists() else {}
    baseline=record(REV)
    for ref in [REV,"origin/explore/renderer-integrated"]:
        info=record(ref)
        revision=info["revision"]
        info["diff"]=[k for k,v in info["objects"].items() if baseline["objects"][k]!=v]
        info["same_render_inputs"]=not info["diff"]
        allrefs[revision]=info
        print(revision,info["diff"])
    path.write_text(json.dumps(allrefs,indent=2)+"\n")
