"""Freeze the source pixels underlying every comparison after all tickets exit."""
from trial import *
from PIL import Image
import itertools
import equal_noise as eq

REGIONS={"dark":(619,393,678,462),"right":(710,304,775,475),"reflection":(495,525,785,720)}
def roi(a,box):
    x,y,r,b=box
    return a[y:b,x:r]
def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))
def root(row):
    return U/row.get("same_as",row["tag"])
def raw(row):
    f,=root(row).glob("*.f32")
    assert sha(f)==row["raw"]
    wh=(360,640,3) if row.get("scene") in ("opaque","plane") else (720,1280,3)
    return np.fromfile(f,"<f4").reshape(wh)
def pic(row):
    f,=root(row).glob("perfume_glass*png" if row["label"]=="cycles" else "*.png")
    assert sha(f)==row["png"]
    return rgb(f)
def timing(name):
    records=get(E/f"{name}.json")
    assert len(set(x["owner"] for x in records))==1
    results=[]
    for scene in sorted(set(x["scene"] for x in records)):
        k=[x for x in records if x["scene"]==scene]
        assert all("trans false" in x["wavefront"] for x in k)
        assert len(k)%2==0
        for n in range(0,len(k),2):
            first,second=k[n:n+2]
            b,c=sorted([first,second],key=lambda r:r["label"])
            assert b["label"]=="base" and c["label"]=="guard"
            for key in ("source","cap","flags"):assert b[key]==c[key]
            a,x=raw(b),raw(c)
            d=np.abs(a-x)
            delta=abs(pic(b).astype(int)-pic(c).astype(int))
            results.append(dict(scene=scene,seed=int(b["flags"]["SEED"]),id=n//2,order=first["label"],same=b["raw"]==c["raw"],
                display_same=b["png"]==c["png"],same_active=b["active"]==c["active"],
                change=int((delta.max(axis=2)>0).sum()),peak_code=int(delta.max()),mae_code=float(delta.mean()),
                linear_rmse=float(np.sqrt(np.mean(d.astype("d")**2))),peak_linear=float(d.max()),
                energy_pct=float((x.mean(dtype="d")/a.mean(dtype="d")-1)*100),base=b["warm"],candidate=c["warm"],
                base_trace=b["row"]["trace_ms"],candidate_trace=c["row"]["trace_ms"],
                change_pct=100*(c["warm"]/b["warm"]-1)))
    return results
def control_summary():
    pairs=timing("products")+timing("physics")
    save(E/"control-pairs.json",pairs)
    for key in ("phone_dark","speaker_light","opaque","plane"):
        p=[a for a in pairs if a["scene"]==key]
        print(key,np.round([st.median(x[q] for x in p) for q in ("base","candidate","change_pct")],4),
              sum(x["same"] for x in p),max(x["peak_code"] for x in p),max(abs(x["energy_pct"]) for x in p))
    # Compare within-build variation to across-build variation.
    phone=[r for r in get(E/"products.json") if r["scene"]=="phone_dark"]
    comparisons=[]
    for seed in (365,2027):
        sample=[r for r in phone if r["flags"]["SEED"]==str(seed)]
        im=[pic(r).astype('i2') for r in sample]
        for a,b in itertools.combinations(range(len(sample)),2):
            g=abs(im[a]-im[b])
            comparisons.append(dict(seed=seed,a=sample[a]["tag"],b=sample[b]["tag"],
                  pair="within-"+sample[a]["label"] if sample[a]["label"]==sample[b]["label"] else "across",
                  mae=float(g.mean()),peak=int(g.max()),pixels=int((g.max(axis=2)>0).sum())))
    save(E/"phone-repeat.json",comparisons)
    for name in ["within-base","within-guard","across"]:
        k=[r for r in comparisons if r["pair"]==name]
        print(name,len(k),max(r["pixels"] for r in k),max(r["peak"] for r in k),np.mean([r["mae"] for r in k]))
def metrics(x,y,disp,base):
    s=eq.score(x,y)
    delta=disp.astype(int)-base.astype(int)
    s.update(mean=float(x.mean(dtype="d")),reference=float(y.mean(dtype="d")),display_mae=float(abs(delta).mean()),
             display_rmse=float(np.sqrt(np.mean(delta.astype("d")**2))),display_max=int(abs(delta).max()))
    return s
def collect(groups):
    assert budget()<2250_000_000
    path=INPUT/"common.npy"
    assert sha(path)==get(E/"display.json")["source"]
    ref=np.load(path,allow_pickle=False)
    truth=rgb(U/"display/truth.png")
    assert sha(U/"display/truth.png")==get(E/"display.json")["png"]
    archive={}
    for k,rect in REGIONS.items():
        archive["ref_"+k]=roi(ref,rect)
        archive["png_ref_"+k]=roi(truth,rect)
    data=[]
    for key in groups:
        rec=get(E/f"{key}.json")
        assert len(set(r["owner"] for r in rec))==1 and rec[0]["label"]=="cycles"
        for r in rec:
            x=raw(r)
            img=pic(r)
            assert img.shape==x.shape==truth.shape==ref.shape
            row=dict(ticket=key,tag=r["tag"],label=r["label"],seed=int(r["row"].get("transport",{}).get("seed",r.get("flags",{}).get("SEED",-1))),
                  warm=r["warm"],cap=r["row"]["spp"],full=metrics(x,ref,img,truth))
            for region,box in REGIONS.items():
                chip=roi(x,box)
                face=roi(img,box)
                row[region]=metrics(chip,roi(ref,box),face,roi(truth,box))
                if key in ("primary","high","extra","fresh"):
                    archive[r["tag"]+"_"+region]=chip
                    archive["png_"+r["tag"]+"_"+region]=face
            if r["label"]=="cycles":control=row["full"]
            row["noise_ok"]=eq.passes(row["full"],control)
            data.append(row)
    save(E/"results.json",data)
    np.savez_compressed(E/"regions.npz",**archive)
    print(len(data),budget(),flush=True)
if __name__=="__main__":
    control_summary()
    if len(sys.argv)>1:collect(sys.argv[1:])
