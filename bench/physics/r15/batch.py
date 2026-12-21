"""Alternating paired runs. All child invocations in a comparison share the same lease."""
from trial import *

def collect(name,conditions):
    result=[]
    assert not (E/(name+".json")).exists()
    for label,idx,cap,ui,seed,runs,physical in conditions:
        tag=f"{name}-{len(result):02d}-{label}-{seed}"
        r=draw(tag,label,idx,cap,ui,seed,runs,physical)
        result.append(r)
        save(E/(name+".json"),result)
        log=(U/"log"/(tag+".txt")).read_text()
        desc=[x for x in log.splitlines() if "hb: metal wf" in x]
        if desc:r["wavefront"]=desc[0].strip()
        # Every render retains its linear and display hashes. Duplicate draws of
        # controls are disposable only after both outputs match the first draw.
        old=next((p for p in result[:-1] if p["label"]==label and p.get("scene")==r.get("scene")
                  and p.get("cap")==cap and p.get("flags")==r.get("flags")),None)
        if old is not None and old["raw"]==r["raw"] and old["png"]==r["png"]:
            r["same_as"]=old["tag"]
            for pat in ("*.png","*.f32"):
                f,=(U/tag).glob(pat)
                assert f.parent==U/tag and not f.is_symlink() and sha(f) in (r["raw"],r["png"])
                f.unlink()
        save(E/(name+".json"),result)
        lease()
    print(name,"bytes",budget(),flush=True)
def control(name,configs,repeat=4,runs=5):
    pairs=[]
    for i in range(repeat):
        for j,(idx,cap,ui,phys) in enumerate(configs):
            seed=SEEDS[(i//2)%2]
            order=("base","guard") if (j+i)%2==0 else ("guard","base")
            pairs.extend((label,idx,cap,ui,seed,runs,phys) for label in order)
    collect(name,pairs)
def glass(name,labels,seeds,cap=320,ui=.003,runs=4):
    work=[("cycles",0,512,None,0,4,False)]
    for k,seed in enumerate(seeds):
        for label in (labels if k%2==0 else labels[::-1]):
            work.append((label,0,cap,ui,seed,runs,False))
    collect(name,work)
if __name__=="__main__":
    lease()
    kind,key=sys.argv[1:3]
    if kind=='main':glass(key,["base","guard"],SEEDS[:3])
    elif kind=='check':
        roi("stack")
        control(key,[(3,64,0,True),(1,128,.017,False),(2,80,.03,False),(4,64,.01,True)],1,2)
    elif kind=='products':control(key,[(1,128,.017,False),(2,80,.03,False)],int(sys.argv[3]))
    elif kind=='phys':control(key,[(3,64,0,True),(4,64,.01,True)],int(sys.argv[3]))
    elif kind=='layer':collect(key,[("stack",0,320,.003,365,4,False),("guard",0,320,.003,365,4,False)])
    elif kind=='budget':
        # The same adaptive threshold, more room only for long-running samples.
        cap=int(sys.argv[3])
        assert cap in (384,448,576,640,768,896,1024)
        glass(key,["guard"],SEEDS[:3],cap=cap)
    elif kind in ("extra","holdout"):glass(key,["guard"],SEEDS[3:])
    elif kind=="calibrate":collect(key,[("cycles",0,512,None,0,2,False)])
    else:raise ValueError(kind)
