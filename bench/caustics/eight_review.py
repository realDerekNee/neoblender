"""Offline check of the R8 replay, including the unchanged Cycles controls.

No dispatch, no timing. Keep failures like the two spatial tests visible.
"""
import json
import re
from pathlib import Path

from glass_round import criteria, csvfile, evaluate, load, out, read, sha
from physics_r8 import REV, SUITE, before, dest, inputs


def white(log):
    values = []
    assert "test result: ok. 9 passed; 0 failed;" in log
    for sample in re.findall(r"glass r=(\S+) eta=(\S+) mu=(\S+) R=(\S+) T=(\S+)", log):
        rough, ior, mu, r, t = map(float, sample)
        values.append(dict(roughness=rough, ior=ior, cosine=mu, reflection=r, transmission=t,
                           total=round(r+t,6), error_pct=round(100*(r+t-1),5)))
    assert len(values)==18 and len({(x["roughness"],x["ior"],x["cosine"]) for x in values})==18
    assert all(abs(x["error_pct"])<=1. for x in values)
    return values


def audit_table(base):
    root = base/"audit/physics_probe"
    rows = []
    # The official scorer also returns nonzero for an outstanding spatial
    # test. Read the actual rows of each group in both modes.
    for mode in ("physics", "product"):
        for file, group, which, count in (("checks","common","passed",45), ("needle","tiny","passed",6),
                                           ("cycles","energy","passed",9), ("cycles","spatial","spatial_passed",9)):
            records = [r for r in read(root/(file+".csv")) if r.get("profile",r.get("run"))==mode]
            rows.append(checks(mode, group, records, which, count))
    for mode in ("lamp-0","lamp-1"):
        items = [r for r in read(root/"lamp.csv") if r["run"]==mode]
        rows.append(checks(mode,"mirror",items,"passed",6))
    return rows


def checks(mode, group, records, column, size):
    names = [r.get("case", r.get("check")) for r in records]
    assert len(set(names))==len(names)==size, (mode, group, names)
    assert all(r[column] in ("True","False") for r in records)
    failed = [name for name,r in zip(names,records) if r[column]!="True"]
    return dict(mode=mode, group=group, n=size, passed=size-len(failed), failed=" ".join(sorted(failed)))


def audit():
    source = json.loads((dest/"audit/record.json").read_text())
    assert source["revision"]==REV and source["suite"]==SUITE
    values = white((dest/"white.log").read_text())
    csvfile(dest/"white.csv", values)
    print("Max white error (%)",max(abs(x["error_pct"]) for x in values))
    old, new = audit_table(before), audit_table(dest)
    compared = []
    for a,b in zip(old,new,strict=True):
        assert (a["mode"],a["group"],a["n"])==(b["mode"],b["group"],b["n"])
        failures = sorted(set(b["failed"].split())-set(a["failed"].split()))
        compared.append(dict(**b, r7_passed=a["passed"],r7_failed=a["failed"],new_failures=" ".join(failures)))
    csvfile(dest/"audit-change.csv",compared)
    return not any(r["new_failures"] or (r["group"]!="spatial" and r["failed"]) for r in compared)


def score_frames():
    quality = {(r["scene"],r["w"],r["tag"]):r for r in read(before/"quality.csv")}
    chosen = {(r["scene"],r["w"],r["tag"]):r for r in read(before/"ported.csv")}
    comparisons = read(dest/"port-check.csv")
    assert len(comparisons)==len(inputs)==len({r["tag"] for r in comparisons})
    pending, rows, unavailable = set(chosen), [], []
    for r in comparisons:
        name,w,tag = r["scene"],r["w"],r["tag"]
        old = (name,w,tag.replace("-r8scene-","-r7scene-"))
        if old not in quality:
            # Keep a complete list of missing reference pairs. Still
            # publish scores for other frames, never declare a full pass.
            unavailable.append(old)
            continue
        q = quality[old]
        pending.discard(old)
        # Even if R8 and R7 match byte for byte, re-evaluate the output
        # against the same reference and the single-frame Cycles tier.
        cy, = (v for (sc,width,k),v in quality.items() if sc==name and width==w and k.startswith("tier"))
        ref = out/q["ref"]
        replay, = json.loads((dest/"replay"/w/name/tag/"results.json").read_text())
        png = Path(replay["png"])
        assert sha(ref)==q["ref_sha"]==cy["ref_sha"]
        assert sha(png)==r["r8_sha"] and sha(out/q["png"])==r["r7_sha"]==q["png_sha"]
        assert sha(out/cy["png"])==cy["png_sha"]
        scores = evaluate(name,int(w),load(ref),load(png))
        drift = {m:round(scores[m]-float(q[m]),7) for m in criteria}
        delta = {m:round(scores[m]-float(cy[m]),7) for m in criteria}
        if r["identical"]=="1":
            assert not any(drift.values())
        missed = " ".join(k for k,v in delta.items() if v<0)
        if name=="water" and w=="1920" and r["edge_ok"]!="18":
            missed += " widths"
        rows.append(dict(scene=name,w=w,tag=tag,selected=int(old in chosen),control=cy["tag"],
                         ref=q["ref"],ref_sha=q["ref_sha"],missed=missed,
                         **{"vs_r7_"+m:v for m,v in drift.items()},**{"vs_cy_"+m:v for m,v in delta.items()}))
    csvfile(dest/"quality-change.csv",rows)
    seen = {(r["scene"],r["w"]) for r in rows if r["selected"]}
    required = {(s,str(w)) for s,w,*_ in inputs}
    if pending or unavailable or seen!=required:
        print("Unverified input pairs", sorted(required-seen), "unscored films", len(unavailable),
              "absent selections", sorted(pending))
        return False
    return not any(r["missed"] for r in rows if r["selected"])


if __name__=="__main__":
    clean = audit()
    good = score_frames()
    print("Audit, no additional failures",clean)
    print("Selected images, matched",good)
    if not clean or not good:
        raise SystemExit(1)
