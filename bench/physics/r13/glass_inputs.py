"""Read the same generated scene definitions to disambiguate primary and secondary glass."""
import hashlib
import json
import sys

from lineage import D,H,HERE
sys.path.insert(0,str(HERE.parent/"r11"))
from drive import Run
from compare import js,read,save


def main():
    run=Run(H)
    run.valid()
    from random10 import runner
    assert js(D/"main/r5.json")["signature"]==js(D/"main/r6.json")["signature"]==runner.signature()
    cases=runner.draw()
    raw=read(D/"main/r6.csv")
    assert len(cases)==len(raw)==1000 and list(cases)==[r["case"] for r in raw]
    rows=[]
    for r in raw:
        k=r["case"]
        batch=cases[k]
        tags=runner.tags(batch)
        assert all(str(v)==r[n] for n,v in tags.items())
        objects=batch["objects"]
        def rough(slot):
            ob=objects.get(slot,{})
            return ob["material"]["roughness"] if ob.get("node")=="glass" else ""
        layers=[name for name in objects if rough(name)==0]
        assert set(layers)<={"hero","side"}
        source=json.dumps(batch,sort_keys=True,allow_nan=False).encode()
        rows.append(dict(case=k,hero=r["node"],side=r["side"],hero_glass=rough("hero"),side_glass=rough("side"),
                         smooth=" ".join(layers),usable=int(r["status"]!="black-both"),
                         scene_sha256=hashlib.sha256(source).hexdigest()))
    print("smooth exits eligible",sum(bool(r["smooth"]) and r["usable"] for r in rows))
    save(D/"glass-inputs.csv",rows)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    main()
