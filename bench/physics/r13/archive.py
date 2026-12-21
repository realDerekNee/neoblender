"""Assemble baseline and exact step records for a checkout-independent replay."""
import shutil
import sys

from lineage import BUNDLE,D,HERE,H,F,PREV,git,rev,sha
sys.path.insert(0,str(HERE.parent/"r11"))
from drive import Run,dump
from compare import read,js
from verify import gates

GUARD="02a2322edca814db2dafd575682478d4c989eee7"
OTHER=HERE/"ports/zero-guard.bundle"
BASEFILES=["build.json","probe.json","white.txt","checks.csv","needle.csv","cycles.csv",
           "energy.csv","summary.csv","scan.csv"]


def controls(complete):
    src=js(D/"source.json")
    assert src["base"]==F and src["head"]==H and src["bundle"]==sha(BUNDLE.read_bytes())
    assert rev(GUARD+"^1")==H
    assert git("bundle","list-heads",str(OTHER)).decode().split()==[GUARD,"refs/heads/audit/physics-r13-zero-guard"]
    git("bundle","verify",str(OTHER))
    assert git("diff","--name-only",H,GUARD).decode().split()==["crates/neoblender-render/examples/production.rs"]
    check={"guard":GUARD,"guard_bundle":sha(OTHER.read_bytes()),"commits":[]}
    old=read(PREV/"r11-steps.csv")
    for step,ref in enumerate([r["commit"] for r in src["steps"]]+[GUARD]):
        v=Run(ref)
        build=v.valid()
        actual=build["binaries"][v.name]
        original=old[min(step,5)]["probe_sha256"]
        assert actual==original,(step,actual,original)
        if step in (6,7,8):
            assert rev(ref+":crates/neoblender-render/src")==src["steps"][5]["src"]
        if step==7: out=D/"main"
        else: out=D/"stages"/str(step)
        out.mkdir(exist_ok=True,parents=True)
        names=BASEFILES.copy() if complete else ["build.json"]
        if complete and step in (7,8):names.append("nodes.csv")
        for name in names:shutil.copyfile(v.outputs/name,out/name)
        proof=dict(step=step,commit=ref,probe=actual,metal=build["metallib_sha256"],
                   production=build["binaries"].get("production"),adapter=build["adapter"])
        if complete:proof.update(gates=gates(out))
        check["commits"].append(proof)
    assert len({c["adapter"] for c in check["commits"]})==1
    assert len({c["metal"] for c in check["commits"][5:]})==1
    assert check["commits"][6]["production"]==check["commits"][7]["production"]
    freeze=D/"freeze"
    freeze.mkdir(exist_ok=True)
    for name in BASEFILES+["nodes.csv","r5.csv","r6.csv","validation.json","r11-steps.csv","source.json"]:
        shutil.copyfile(PREV/name,freeze/name)
    dump(D/"stages.json" if complete else D/"fingerprints.json",check)
    print("Matched all nine probes and the identical step 6/7 production pair",flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    controls("complete" in sys.argv)
