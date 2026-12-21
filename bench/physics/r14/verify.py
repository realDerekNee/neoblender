"""Portable CPU-only verification of the tables and counterfactuals. Requires NumPy; no renderer."""
import csv,sys,hashlib,math,json
from collections import Counter
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
from replay import tables,SEEDS,T
from build import D,J,sha,read,steps

def rows(key):
    with (D/(key+".csv")).open() as f:return list(csv.DictReader(f))
def select(key,**sel):
    return [r for r in rows(key) if all(r[k]==str(v) for k,v in sel.items())]
def same(a,b,tol=2e-12):
    assert math.isclose(float(a),float(b),abs_tol=tol,rel_tol=tol),(a,b)
def check_digest(a,d):
    assert hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()==d
def bind():
    p=read(D/"mini-provenance.json")
    assert p["head"]=="556902f7f6995a235da414600b6c153308e971a6"==steps[0]["commit"]
    assert p["flags"]["NB_SCENE_TRANSPORT"]==T and p["flags"]["NB_ADAPTIVE_MIN"]==1
    assert p["eligible"] is False and p["roi"]==[619,393,678,462]
    assert sha(J/"perfume_glass.nb")=="fd0f7ccc52c2637bf834dae33becccbefa2a91626498b1242311ec08cc73cb6c"
    ref=np.load(D/"ref-roi.npy",allow_pickle=False)
    assert ref.shape==(69,59,3)
    check_digest(ref,"9b0a7e382ac623ab659862fe2eb774d55df56aa65f1e825dd33d3c0bc2cf45eb")
    truth=ref.mean(dtype="d")
    same(truth,.026246385077446248)
    mini=select("mini-regions",region="dark")
    assert len(mini)==9 and len(rows("mini-regions"))==27
    for r in mini:
        assert r["eligible"]=="False" and r["ref"]==p["ref_sha256"]
        same(truth,r["reference_mean"])
        same(r["local_bias_pct"],100*(float(r["linear_mean"])/truth-1))
    assert len(steps)==8 and steps[2]["commit"].startswith("e89f5b49") and steps[7]["commit"].startswith("e26e840a")
    for k in list(range(8))+["tags","sequence"]:
        m=read(D/f"build-{k}.json")
        assert m["example"]==sha(J/"dark14.rs") and str(k)==m["label"]
        if isinstance(k,int):
            assert m["original"] and m["base"]==steps[k]["commit"] and m["library"]==steps[k]["metal"]
        else:assert not m["original"] and m["base"]==p["head"]
    return ref

def controls(truth):
    curves=rows("curves")
    assert len(curves)==19*8
    key=lambda r:(r["test"],int(r["spp"]),int(r["minimum"]),int(r["seed"]))
    book={key(r):r["digest"] for r in curves}
    assert len(book)==len(curves)
    for row in curves+rows("stack")+rows("pilot"):
        assert int(row["seed"]) in SEEDS and int(row["spp"]) not in (512,160)
        same(row["bias"],100*(float(row["mean"])/truth-1))
        if row["test"]!="other":assert row["digest"]==book[key(row)]
    assert Counter((r["step"],r["test"],int(r["seed"])) for r in rows("stack"))==Counter(
           (str(i),k,s) for i in range(8) for k in ("early","fixed") for s in SEEDS[:3])
    positive={}
    for row in rows("controls"):
        test=row["test"]
        seed,step=int(row["seed"]),int(row["step"])
        args=T.split(",")
        if test.startswith("unclamped"):
            args[1]="0.0"
            positive[test,seed,step]=row["digest"]
        elif test.startswith(("pad","stack")):
            assert row["digest"]==book["fixed" if float(row["ui"])==0 else "early",320,1,seed]
        else:
            args[{"g":4,"d":5,"t":6}[test[0]]]=test[1:]
        assert args==row["transport"].split(",")
    for test in ("unclamped","unclampedEarly"):
        for seed in SEEDS:assert positive[test,seed,1]!=positive[test,seed,2]
    for k in ("stackMore","stackMoreFixed"):
        assert {int(r["seed"]) for r in select("controls",test=k,step=7)}==set(SEEDS[3:])
    assert {r["test"] for r in rows("controls") if r["test"][0]=="g"}=={"g0","g1","g2","g3"}
    for k,cmd in [("early",("early",320,1)),("fixed",("fixed",320,1)),("floor128",("floor",320,112)),
                  ("floor192",("floor",320,176)),("floorAuto",("floor",320,0)),
                  ("pilot16",("fixed",16,1)),("fixed1024",("fixed",1024,1))]:
        group=select("tag",test=k)
        assert len(group)==8 and {int(r["seed"]) for r in group}==set(SEEDS)
        for r in group:
            assert r["stock"]==r["tagged"]==book[cmd+(int(r["seed"]),)]
            assert float(r["max_error"])==0
            same(sum(float(r[x]) for x in ["T0","T1","T2","T3","T4","T5","T6","T7plus"]),r["total"],2e-7)
            assert all(float(r[x])==0. for x in ("TIR","nTIR","DG","D","table"))
            assert 0<=float(r["exitKilled"])<=float(r["exitRR"])
            assert float(r["Exit2"])>.999*float(r["total"])
    assert len(rows("tag"))==56
    return book

def cpu(key,conditions):
    meta=read(D/f"cycles-{key}.json")
    assert meta["device"]=="CPU" and meta["version"]=="5.3.0"
    groups={}
    for r in rows("cycles-"+key):
        case=r["name"]+"-"+r["seed"]
        assert case in meta["cases"] and int(r["spp"])==meta["cases"][case]["spp"]
        assert float(r["residual"])<2.e-6
        g=groups.setdefault(case,{})
        assert r["layer"] not in g
        g[r["layer"]]=r
    assert set(groups)==set(meta["cases"])
    for name,g in groups.items():
        assert len(g)==18
        val=lambda k:float(g[k]["mean"])
        same(sum(val(k) for k in [a+b+"RGB" for a in ("Trans","Gloss","Diff") for b in ("Dir","Ind")]+["Emit","Env"]),val("Combined"),1e-6)
    for seed in (365,2027):
        stock=groups[f"stock-{seed}"]
        assert float(stock["TransIndRGB"]["mean"])>.9999*float(stock["Combined"]["mean"])
        for k in conditions:assert groups[f"{k}-{seed}"]["Combined"]["digest"]==stock["Combined"]["digest"]
    return groups

def replay(book):
    with np.load(D/"roi.npz",allow_pickle=False) as z:v={k:z[k] for k in z.files}
    assert np.array_equal(v["ref"],np.load(D/"ref-roi.npy",allow_pickle=False))
    assert np.array_equal(v["seeds"],SEEDS)
    for k,s in enumerate(SEEDS):
        for name,key in [("a",("early",320,1)),("f",("fixed",320,1)),("long",("fixed",1024,1)),
                         ("auto",("floor",320,0)),("m128",("floor",320,112)),("m192",("floor",320,176))]:
            check_digest(v[name][k],book[key+(s,)])
        seq=select("sequence",seed=s)[0]
        assert seq["digest"]==book["fixed",320,1,s]
        assert len(v[f"value{k}"])==int(seq["strong"])
        same(v[f"value{k}"].sum(),seq["strong_sum"])
        assert int(seq["stop"])==v["stop"][k].sum()
        if k<2:
            m=select("mini-regions",region="dark",cap=320,seed=s)[0]
            same(v["post"][k].mean(dtype="d"),m["linear_mean"])
    for key,actual in tables(v).items():
        expected=rows(key)
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):
            assert a.keys()==b.keys()
            for k in a:
                if isinstance(a[k],str):assert a[k]==b[k],(k,a[k],b[k])
                else:same(a[k],b[k],1e-10)
    return v


def verify_cycles():
    base=cpu("base",[])
    depth=cpu("depth",["nocaustic","noreflect","norefract","t8"])
    mask=cpu("mask",["dummy","dummyexit","tir","outertir","innertir","stockend"])
    light=cpu("light",["plain","on","d0","stockend"])
    assert list(map(len,(base,depth,mask,light)))==[2,34,26,52]
    for seed in (365,2027):
        stock=f"stock-{seed}"
        assert base[stock]["Combined"]["digest"]==depth[stock]["Combined"]["digest"]==light[stock]["Combined"]["digest"]
        for name in ("exit","outerexit","innerexit","subcritical","back","always"):
            assert float(mask[f"{name}-{seed}"]["Combined"]["mean"])<4e-7
        v=lambda x:float(light[f"{x}-{seed}"]["Combined"]["mean"])
        assert v("off")==v("d1p")==0 and v("shot_back")>.9999*v("stock")
        for bins in ([f"t{i}" for i in range(9)]+["t9p"],["g0","g1","g2","g3p"],
                     ["d0","d1p"],["shot_strip_l","shot_strip_r","shot_top","shot_back","shot_key"]):
            same(sum(v(k) for k in bins),v("stock"),1e-7)
    def energy(name):return np.mean([float(light[f"{name}-{s}"]["Combined"]["mean"]) for s in (365,2027)])
    return {k:energy(k) for k in ("stock","t4","t6","t8","g2","shot_back")}

def explain(v,light):
    n=v["n_a"].astype(int)
    assert int(n.sum())==3574752 and (n==16).sum()==22318
    assert np.array_equal(n==16,~v["ring"])
    visible=Counter()
    frequencies=Counter()
    for row in rows("paths"):
        name,src=row["path"].split("_")
        assert src=="lamp" and set(name)<=set("AXRIaxri")
        t=sum(k in "AXax" for k in name)
        g=sum(k in "RIri" for k in name)
        assert name.count("X")>=1 and name.count("x")>=1
        frequencies["t",t]+=int(row["hits"])
        frequencies["g",g]+=int(row["hits"])
        visible[name]+=int(row["hits"])
    assert frequencies==Counter({("t",4):4070,("t",6):12665,("t",8):10560,("g",2):27188,("g",4):107})
    assert visible["AaxIaxIaxX"]==10502
    # Energy is conditional on each pixel's own final sample count, never a pooled path average.
    raw=v["a"].mean(axis=-1,dtype="d")
    fixed=v["f"].mean(axis=-1,dtype="d")
    truth=v["ref"].mean(dtype="d")
    ratio=(fixed-raw)[n==16].sum()/(fixed-raw).sum()
    assert .9987<ratio<.9989
    print("first-stop share of loss %.5f%%, n16 %d/%d" % (100*ratio,(n==16).sum(),n.size))
    for key,code in (("early","a"),("fixed","f"),("fixed1024","long")):
        a=select("tag",test=key)
        assert all(int(r["n16"])==int((v["n_"+code][SEEDS.index(int(r["seed"]))]==16).sum()) for r in a)
        same(np.mean([float(r["total"]) for r in a]),v[code].mean(dtype="d"),1e-7)
    bucket=lambda key,field:np.mean([float(r[field]) for r in select("tag",test=key)])
    loss=bucket("fixed","total")-bucket("early","total")
    for key in ("T4","T6","T7plus"):
        pct=100*(bucket("fixed",key)-bucket("early",key))/loss
        print(key,"lost %.4f%%, Cycles %.4f%%"%(pct,100*light[{"T4":"t4","T6":"t6","T7plus":"t8"}[key]]/light["stock"]))
    for name,vals in [("early",raw),("fixed",fixed),("long",v["long"])]:
        print(name,"mean %.8f bias %+.4f%%"%(vals.mean(dtype="d"),100*(vals.mean(dtype="d")/truth-1)))
    for label,g in [("samecost",rows("samecost")),("off-diagonal",select("pairs",independent=1))]:
        print(label,"mean bias %+.4f%%"%(np.mean([float(r["bias"]) for r in g])))
    assert sum(int(r["total"]) for r in rows("samecost"))==int(n.sum())

def verify():
    if not __debug__:raise RuntimeError("Use Python without -O")
    ref=bind()
    book=controls(ref.mean(dtype="d"))
    light=verify_cycles()
    arc=replay(book)
    explain(arc,light)
    print("PASS | 8 builds, 56 paired WF taps, 114 Cycles crops, 8 fixed streams, 64 stop-map replays")
if __name__=="__main__":verify()
