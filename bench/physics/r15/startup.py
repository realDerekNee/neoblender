"""Separate process first render, Metal initialization and first kernel timings."""
from trial import *

CONFIG = {"plane":(4,64,.01,True),"opaque":(3,64,0,True),
          "phone_dark":(1,128,.017,False),"speaker_light":(2,80,.03,False)}

def timing(log, k):
    match = re.search("hb: "+k+r"\s+([0-9.]+) ms",log)
    return float(match.group(1)) if match else None

def extract(r,tag):
    log=(U/"log"/(tag+".txt")).read_text()
    assert "trans false" in log and "trans true" not in log
    v={k.replace(" ","_"):timing(log,k) for k in ["metal library","metal init","gpu kernel","gpu render","metal-nn init"]}
    for name in ("metal_init","gpu_kernel","gpu_render"):
        assert v[name] is not None,name
    return dict(tag=tag,scene=r["scene"],label=r["label"],owner=r["owner"],seed=r["hot"]["seed"],
                first=r["row"]["first_ms"],warm=r["warm"],raw=r["raw"],png=r["png"],active=r["active"],**v)

def original():
    save(E/"startup-first.json",[extract(r,r["tag"]) for name in ("physics","products") for r in get(E/(name+".json"))])

def main(scene):
    lease()
    output=E/f"startup-{scene}.json"
    assert not output.exists()
    idx,cap,ui,phys=CONFIG[scene]
    rows=[]
    for i in range(12):
        seed=SEEDS[(i//2)%2]
        for label in (("base","guard") if i%2==0 else ("guard","base")):
            with tempfile.TemporaryDirectory(dir=U) as folder:
                d=Path(folder)
                r=neo(d,label,idx,cap,ui,seed,2,phys)
                r.update(owner=os.getppid())
                entry=extract(r,d.name)
                entry["tag"]=f"startup-{scene}-{i:02d}-{label}"
                rows.append(entry)
                save(output,rows)
                lease()
        print(i,scene,[(r["label"],round(r["first"],2),r["gpu_kernel"]) for r in rows[-2:]],flush=True)
    print("done",scene,budget(),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="original":original()
    else:main(sys.argv[1])
