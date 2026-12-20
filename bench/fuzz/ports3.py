"""Rerender the two original clear-port controls with both kernels and the audit Cycles driver."""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
from contextlib import ExitStack

from paired import AUDIT, HERE, BLENDER, accept, digest, flags, lease
from profiles import plan
from repeat import read
from review2 import write


def job(spp=16384):
    p = plan("physics")
    p["cases"] = {k:dict(v,spp=spp) for k,v in p["cases"].items() if k.startswith("port")}
    p["reciprocity"] = {}
    return p


def render(dest, probes, *, companion=None):
    dest = dest.resolve()
    dest.mkdir(parents=True)
    inputs = dest/"plan.json"
    inputs.write_text(json.dumps(job()))
    for b, directional in probes.items():
        (dest/b).mkdir()
        (dest/b/"source.json").write_text(json.dumps(dict(commit=(AUDIT/(b+".sha")).read_text().strip(),
            binary=digest(AUDIT/b), env=flags("metal","physics",0,directional))))
    env = {k:v for k,v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
    script = HERE.parent/"physics"/"paired_cycles.py"
    (dest/"reference.sha").write_text(digest(script))
    cmd = [BLENDER,"-b","--factory-startup","--python-exit-code","2","-P",str(script),"--",str(inputs)]
    with ExitStack() as stack:
        stream = lambda path: stack.enter_context(path.open("w"))
        with lease():
            ref = sp.Popen(cmd, stdout=stream(dest/"cycles.log"),stderr=sp.STDOUT,env=env)
            try:
                if companion is not None:
                    companion()
                for b in probes:
                    out = dest/b
                    meta = read(out/"source.json")
                    if meta["binary"] != digest(AUDIT/b):
                        raise ValueError(b)
                    sp.run([str(AUDIT/b), str(inputs), str(out), "metal"], check=True,
                           stdout=stream(out/"data.jsonl"), stderr=stream(out/"run.log"),
                           env=dict(env, **meta["env"]), timeout=600)
                if ref.wait(timeout=600):
                    raise ValueError("Cycles failed")
            finally:
                if ref.poll() is None:
                    ref.terminate()
                    ref.wait()


def report(dest, probes):
    p = read(dest/"plan.json")
    if p != json.loads(json.dumps(job())) or (dest/"reference.sha").read_text() != digest(HERE.parent/"physics/paired_cycles.py"):
        raise ValueError("port inputs changed")
    actual = read(dest/"actual.json")
    y = {}
    for k,v in p["cases"].items():
        if actual[k]["settings"] != dict(p["cycles"], seed=v["seed"], samples=v["spp"]):
            raise ValueError(k)
        y[k] = accept.rgb(dest,k,v)
    scores = []
    for b,directional in probes.items():
        out = dest/b
        meta = read(out/"source.json")
        records = [json.loads(s) for s in (out/"data.jsonl").read_text().splitlines()]
        if (len(records) != 4 or {r["name"] for r in records} != p["cases"].keys() or
                meta["env"] != flags("metal","physics",0,directional)):
            raise ValueError(b)
        x = {}
        for r in records:
            k = r["name"]
            v = p["cases"][k]
            if (r["seed"],r["spp"],r["denoiser"],r["device"]) != (v["seed"],v["spp"],"none","metal"):
                raise ValueError(k)
            x[k] = accept.rgb(out,k,v)
        for label in ("port2","port60"):
            score = accept.compare_pair("physics",label,p["cases"],x,y,x,y)
            scores.append(dict(probe=b, **score))
            print(b,label,*(round(score[k],4) for k in ("delta_pct","nrmse_pct","neo_half_error_pct","cycles_half_error_pct")))
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("probe")
    p.add_argument("--check",action="store_true")
    a = p.parse_args()
    probes = {"shortgap":False, a.probe:True}
    if not a.check:
        render(a.path,probes)
    write(a.path/"ports.csv", report(a.path,probes))
