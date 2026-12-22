"""R1/R6 correctness probes, outside the 18 paired wall clocks."""
from pathlib import Path
import subprocess
import tempfile

from plan import ROOT,HERE,check,clean_env,data,digest,write


def receipt(output, identity):
    p=output/"physical.json"
    if not p.exists():
        return False
    doc=data(p)
    if doc["run"]!=identity or doc["device"]!="metal":
        return False
    for name in ("product","physics"):
        for key,n in (("common",45),("needle",6)):
            r=doc[name][key]
            if r["total"]!=n or r["passed"]!=n or digest(output/f"{name}-{key}.csv")!=r["sha256"]:
                return False
        from quality import inspect_ticket
        inspect_ticket(output,"audit-"+name)
    return True


def run(exe, output, identity, queue=None):
    import json
    from physics.fixtures import build
    from physics.profiles import needle_cases,PORT60
    from physics.score import metrics,save
    device="metal" if queue is not None else "cpu"
    proof={"run":identity,"device":device,"probe":digest(exe)}
    for name in ("product","physics"):
        options=data(HERE/"physics"/(name+".json"))
        expected=options["inputs"]["cases"]
        main=set(build()["cases"])
        lights=set(needle_cases())
        check(main|lights==set(expected),"bad physics fixtures")
        with tempfile.TemporaryDirectory(dir=output/".scratch") as scratch:
            folder=Path(scratch)
            write(folder/"inputs.json",options["inputs"])
            args=[exe,folder/"inputs.json",folder,device]
            env=clean_env()
            env["TMPDIR"]=scratch
            if queue is not None:
                env.update(options["settings"])
                with queue.take("audit-"+name) as t:
                    text=t.call("probe",args,env)
            else:
                if name=="physics":
                    env["NB_PHYSICS_REFERENCE"]="1"
                check(args[-1]=="cpu" and exe.name=="physics_audit","CPU probes only")
                text=subprocess.check_output(args,env=env,text=True,cwd=ROOT)
            rows=[json.loads(line) for line in text.splitlines() if line.startswith("{")]
            named=[r for r in rows if "name" in r]
            check(len(rows)==len(named)+24 and len(named)==len(expected),"incomplete reciprocity or image probes")
            for r in named:
                scene=expected[r["name"]]
                check((r["device"],r["spp"],r["seed"],r["denoiser"])==
                      (device,scene["spp"],scene["seed"],"none"),"invalid transport proof")
            (folder/"data.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
            groups=[("common",45,metrics(folder,selected=main,port_control=PORT60)),
                    ("needle",6,[x for x in metrics(folder,selected=lights) if not x["check"].startswith("recip_")])]
            proof[name]={}
            for key,total,values in groups:
                check(len(values)==len({v["check"] for v in values})==total,"incomplete "+key)
                for v in values:
                    v.update(run="R26-"+device,branch=name)
                csvfile=output/f"{name}-{key}.csv"
                save(csvfile,values)
                score=sum(bool(x["passed"]) for x in values)
                proof[name][key]=dict(total=total,passed=score,sha256=digest(csvfile))
                print(name,key,score,"/",total,flush=True)
    write(output/"physical.json",proof)
    return proof


if __name__=="__main__":
    import sys
    folder=Path(sys.argv[1]).resolve()
    (folder/".scratch").mkdir(parents=True)
    exe=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else ROOT/"target/release/examples/physics_audit"
    result=run(exe,folder,"offline-diagnostic")
    check(all(x["passed"]==x["total"] for p in ("product","physics") for x in result[p].values()),
          "offline physical audit failed")
