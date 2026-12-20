"""Check the old local environment weight in an isolated build across the complete HDR/no-fog stratum."""
from collections import Counter
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from drive import C, STAGE, Run, compile_probe, dump, footprint, git, instrument, lease, sha, snapshot
from tree_probe import REV, REPORT, replace
from compare import read, js, save, triggers

HERE=STAGE/"scale-one"
BINARY=HERE/"scale_one"
OUTPUT=REPORT/"unit-weight"


def build(v):
    v.valid()
    footprint()
    folder=HERE/"src"
    snapshot(folder,REV)
    instrument(folder)
    cpu=folder/C/"src/pathtracer.rs"
    s=replace(cpu.read_text(),"const ENV_LOCAL_WEIGHT_SCALE: f32 = 2.0;",
              "const ENV_LOCAL_WEIGHT_SCALE: f32 = 1.0;")
    cpu.write_text(s)
    compile_probe(REV,folder,BINARY)
    from library import measure
    code,size,lib=measure(BINARY,(folder/C/"src/metal_pt.metal").read_bytes())
    assert lib==v.valid()["metallib_sha256"]
    OUTPUT.mkdir(parents=True,exist_ok=True)
    dump(OUTPUT/"source.json",dict(integrated=REV,intervention="ENV_LOCAL_WEIGHT_SCALE 2.0 -> 1.0",
        origin=git("rev-parse","910539b5"),native=sha(v.binary),trial=code,metallib=lib,
        instrumented_host=sha(cpu),adapter=sha(folder/C/"examples/audit10.rs"),diagnostic_only=True))
    footprint()


def run(v,key):
    lease()
    footprint()
    m=js(OUTPUT/"source.json")
    assert m["trial"]==sha(BINARY) and m["native"]==sha(v.binary)
    assert v.valid()["adapter"]==m["adapter"]
    from random10 import runner
    assert runner.RENDERER==REV and runner.WORK==v.work
    runner.BIN=BINARY
    runner.DATA=HERE/"batches"
    pool=runner.draw()
    native={r["case"]:r for r in read(v.outputs/(key+".csv"))}
    assert len(native)==1000
    cohort={k:s for k,s in pool.items() if native[k]["hdri"]!="-" and native[k]["fog"]=="0"}
    assert len(cohort)==189 and "r3921" in cohort
    for stage in ("screen","retry"):
        plan=cohort
        if stage=="retry":
            screen=runner.restored(cohort,key,"screen")
            plan={k:dict(cohort[k],spp=1024) for k,s in screen.items() if s["status"]!="pass"}
        existing=runner.restored(plan,key,stage)
        todo={k:s for k,s in plan.items() if k not in existing}
        if todo: runner.measure(runner.DATA/key/stage/"env.json",key,todo,stage)
        assert runner.restored(plan,key,stage).keys()==plan.keys()
    retry=runner.restored(plan,key,"retry")
    parent_screen={r["case"]:r for f in (v.work/"batches"/key/"screen").glob("*.json") for r in js(f)["rows"]}
    receipts=[]
    for path in sorted((runner.DATA/key).glob("*/*.json")):
        info=js(path)
        assert info["signature"]==runner.signature()
        receipts.append({k:info[k] for k in ("stage","settings","blender","seconds","temp_bytes")})
    rows=[]
    for name in cohort:
        b=retry.get(name,screen[name])
        a=native[name]
        assert screen[name]["cycles_digest"]==parent_screen[name]["cycles_digest"]
        equal=int(a["spp"])==b["spp"]
        if equal: assert a["cycles_digest"]==b["cycles_digest"]
        row=dict(case=name,material=a["node"],lights=a["lights"],roughness=a["roughness"],same_budget=equal,
                 native=a["status"],trial=b["status"],native_gate=triggers(a),trial_gate=triggers(b),
                 native_screen=a["screen"],trial_screen=screen[name]["status"],image=b["image"])
        for f in ("spp","delta_pct","nrmse_pct","clip_gap_pp","cycles_digest","neo_digest"):
            row["native_"+f]=a[f]
            row["trial_"+f]=b[f]
        rows.append(row)
    assert all(r["native"] in ("pass","strong","resample") and r["trial"] in ("pass","strong","resample") for r in rows)
    summary=dict(key=key,n=len(rows),retry=len(retry),source=m,identical_cycles_screen=len(rows),
        same_budget_cycles=sum(r["same_budget"] for r in rows),native=Counter(r["native"] for r in rows),
        trial=Counter(r["trial"] for r in rows),
        lost=[r["case"] for r in rows if r["native"]=="pass" and r["trial"]!="pass"],
        gained=[r["case"] for r in rows if r["trial"]=="pass" and r["native"]!="pass"])
    print(summary,flush=True)
    save(OUTPUT/(key+".csv"),rows)
    dump(OUTPUT/(key+".json"),dict(**summary,receipts=receipts,signature=runner.signature()))
    if any(r["image"] for r in rows):
        with ZipFile(OUTPUT/(key+"-failed.zip"),"w",ZIP_DEFLATED) as z:
            for r in rows:
                if r["image"]: z.write(runner.DATA/r["image"],r["image"])
    footprint()
    lease()


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    v=Run(REV)
    action=sys.argv[1]
    if action=="build": build(v)
    elif action in ("r5","r6"): run(v,action)
    else: raise ValueError(action)
