"""Offline R15 audit. No repository, GPU, Blender, or original scene required."""
import hashlib
import json
from pathlib import Path
from statistics import median, mean
import numpy as np
from PIL import Image
import equal_noise as eq

if not __debug__:
    raise RuntimeError("Assertions required. Run without -O.")
ROOT = Path(__file__).resolve().parent
E = ROOT / "evidence"
SEEDS = (365, 2027, 4871, 6827, 8699, 10247, 11699, 13109)
FRESH = (31415,92653,58979,32384,62643,38327,95028,84197)
RECT = {"dark": (619,393,678,462), "right": (710,304,775,475), "reflection": (495,525,785,720)}
FIX = "87256bb79a3afaed4cc5c7b6e1ddff22986baf42"
HEAD = "d97613966dc6b37ad2f67b1f4fbffafd80f6fd4b"

def read(name):
    return json.loads((E / (name+".json")).read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)

def image(path):
    return np.asarray(Image.open(path).convert("RGB"))

def check_frames(z):
    stats = read("moments")
    data = {r["tag"]:r for r in read("results")}
    assert len(data) == len(read("results")) == 34 and data.keys() == stats["data"].keys()
    signed = {}
    tags = {"ref":read("display")["png"]}
    assert read("display")["max_err"] == 0
    assert read("display")["source"] == "d5cd45662fdf1823ca7aee638c0a468ce99ffb73bb474b3a6ac928b939a2c94e"
    for ticket,names,cap in (("primary",["base","guard"],320),("extra",["guard"],320),("high",["guard"],640),
                             ("fresh",["base","guard"],320)):
        records = read(ticket)
        assert len({r["owner"] for r in records}) == 1
        expected = FRESH if ticket=="fresh" else (SEEDS[3:] if ticket=="extra" else SEEDS[:3])
        assert len(records) == len(names)*len(expected)+1
        assert records[0]["label"] == "cycles"
        assert records[0]["row"]["transport"]["seed"] == 0
        for name in names:
            assert [r["hot"]["seed"] for r in records if r["label"]==name] == list(expected)
        for r in records:
            tag = r["tag"]
            a = data[tag]
            assert a["ticket"]==ticket and a["label"]==r["label"] and tag not in signed
            tags[tag] = r["png"]
            signed[tag] = r
            assert a["warm"]==r["warm"]==r["row"]["warm_ms"]
            assert a["cap"]==r["row"]["spp"]
            close(a["dark"]["mean"], r["dark"])
            if r["label"] == "cycles":
                assert r["row"]["device"]=="METAL" and (a["seed"],a["cap"])==(0,512)
                close(r["warm"], median(r["row"]["measured_ms"]))
            else:
                assert (a["seed"],a["cap"])==(r["hot"]["seed"],cap)
                assert r["flags"]["NB_GUIDE_MODE"]=="integrated" and r["flags"]["NB_ADAPTIVE"]=="0.003"
                assert "trans true" in r["wavefront"] and "adapt 0.015" in r["wavefront"]
                assert r["source"]=="fd0f7ccc52c2637bf834dae33becccbefa2a91626498b1242311ec08cc73cb6c"
                close(r["warm"],median(r["hot"]["ms"]))
            # Full-frame sufficient statistics, independent of the saved scores.
            q, m = a["full"], stats["data"][tag]
            mu, delta = np.array(stats["ref_rgb"]), np.array(m["diff_rgb"])
            close(mu+delta, m["rgb"])
            close(q["reference"],mu.mean())
            close(q["mean"],np.mean(m["rgb"]))
            close(q["bias_pct"],100*delta.mean()/mu.mean())
            close(q["rgb_pct"],100*delta/mu)
            close(q["worst_pct"],np.max(np.abs(100*delta/mu)))
            close(q["nrmse_pct"],100*np.sqrt(m["mse"]/stats["ref2"]))
            close(q["noise_pct"],100*np.sqrt((m["mse"]-np.mean(delta**2))/stats["ref2"]))
            close(q["psnr"],-10*np.log10(max(1e-16,m["mse"])))
            assert q["negative"] == m["negative"]
            close(q["display_mae"],m["display_sum"]/m["display_count"])
            close(q["display_rmse"],np.sqrt(m["display_square"]/m["display_count"]))
            assert q["display_max"]==m["display_max"]
            assert a["noise_ok"]==eq.passes(q,data[records[0]["tag"]]["full"])
            for k in RECT:
                f,b = z[tag+"_"+k],z["ref_"+k]
                actual = eq.score(f,b)
                for field,v in actual.items():
                    close(a[k][field],v)
                close(a[k]["mean"],f.mean(dtype="d"))
                close(a[k]["reference"],b.mean(dtype="d"))
                x = np.abs(z["png_"+tag+"_"+k].astype(int)-z["png_ref_"+k])
                close(a[k]["display_mae"],x.mean())
                close(a[k]["display_rmse"],np.sqrt(np.mean(x**2)))
                assert a[k]["display_max"]==x.max()
    if (ROOT/"full").is_dir():
        ref = image(ROOT/"full/ref.png").astype("i2")
        for tag,digest in tags.items():
            path = ROOT/"full"/(tag+".png")
            assert sha(path)==digest
            display = image(path)
            for k,(l,t,r,b) in RECT.items():
                np.testing.assert_array_equal(display[t:b,l:r],z["png_"+tag+"_"+k])
            if tag!="ref":
                x = np.abs(display-ref)
                m = stats["data"][tag]
                assert (x.size,x.sum(),np.square(x,dtype="i8").sum(),x.max()) == tuple(
                    m[s] for s in ("display_count","display_sum","display_square","display_max"))
    assert len(signed)==34
    for name in ("base","guard","cycles"):
        rows = [r for r in data.values() if r["ticket"]=="primary" and r["label"]==name]
        print(name,"dark %.3f%%  noise %.3f%%  warm %.3f ms" % (
            mean(r["dark"]["bias_pct"] for r in rows),mean(r["full"]["noise_pct"] for r in rows),
            median(r["warm"] for r in rows)))
    rows = [r for r in data.values() if r["ticket"] in ("primary","extra") and r["label"]=="guard" and r["cap"]==320]
    assert [len(rows),sum(r["noise_ok"] for r in rows),sum(abs(r["dark"]["bias_pct"])<=2 for r in rows)] == [8,8,5]
    for name in ("base","guard","cycles"):
        rows = [r for r in data.values() if r["ticket"]=="fresh" and r["label"]==name]
        print("fresh",name,"dark %.3f%%  noise %.3f%%  warm %.3f ms  local %d/%d  full %d/%d" % (
            mean(r["dark"]["bias_pct"] for r in rows),mean(r["full"]["noise_pct"] for r in rows),
            median(r["warm"] for r in rows),sum(abs(r["dark"]["bias_pct"])<=2 for r in rows),len(rows),
            sum(r["noise_ok"] for r in rows),len(rows)))
        if name=="guard":
            assert sum(r["noise_ok"] for r in rows)==8
            assert sum(abs(r["dark"]["bias_pct"])<=2 for r in rows)==4
    return signed

def check_boards(z):
    boards = read("boards")
    assert {b["file"] for b in boards} == {name+"-"+k+".png" for name in ("primary","high","fresh") for k in RECT}
    count = 0
    for b in boards:
        path = ROOT/"comparisons"/b["file"]
        assert sha(path)==b["digest"]
        im = image(path)
        for cell in b["boxes"]:
            x,y,w,h = cell["xywh"]
            np.testing.assert_array_equal(im[y:y+h,x:x+w],z[cell["key"]].repeat(2,0).repeat(2,1))
            count+=1
    assert count==159


def check_raw(z,signed):
    prior = {(int(a["spp"]),int(a["seed"]),a["test"]):a for a in read("prior")}
    for label,test in (("guard","fixed"),("base","early"),("stack","fixed")):
        rows = read("roi-"+label+"-320-0.003")
        assert [r["seed"] for r in rows]==list(SEEDS)
        for r in rows:
            p = prior[320,r["seed"],test]
            assert r["digest"]==p["digest"]
            close(r["mean"],float(p["mean"]))
    reference = z["ref_dark"].mean(dtype="d")
    close(reference,0.026246385077446248)
    with np.load(E/"paired-raw.npz",allow_pickle=False) as pairs:
        for r in read("paired-raw"):
            key = "raw-{cap}-{label}-{seed}".format(**r)
            pre,post = pairs[key]
            candidates = [k for k,x in signed.items() if x["label"]==r["label"]
                          and x.get("cap")==r["cap"] and x["hot"]["seed"]==r["seed"]]
            k, = candidates
            assert signed[k]["raw"]==r["full"]
            np.testing.assert_array_equal(z[k+"_dark"],post)
            p = prior[r["cap"],r["seed"],"early" if r["label"]=="base" else "fixed"]
            assert r["same"] and hashlib.sha256(pre.tobytes()).hexdigest()==r["raw"]==r["target"]==p["digest"]
            close(r["before"],100*(pre.mean(dtype="d")/reference-1))
            close(r["post"],100*(post.mean(dtype="d")/reference-1))
            close(r["post"]-r["before"],r["delta"])
        assert len(read("paired-raw"))==len(pairs.files)==9

    with np.load(E/"confirm-raw.npz",allow_pickle=False) as pairs:
        records = read("confirm-raw")
        assert len(pairs.files)==24 and [r["seed"] for r in records]==list(FRESH)
        assert len({r["owner"] for r in records})==1
        for r in records:
            seed,k = r["seed"],r["tag"]
            assert r["matches_fixed"] and r["matches_measured"]
            assert r["full"]==signed[k]["raw"] and signed[k]["hot"]["seed"]==seed
            assert signed[k]["label"]=="guard" and k.startswith("fresh-")
            np.testing.assert_array_equal(pairs[f"confirm-{seed}"],pairs[f"fixed-{seed}"])
            np.testing.assert_array_equal(z[k+"_dark"],pairs[f"post-{seed}"])
            for prefix,field in (("confirm","before"),("fixed","fixed"),("post","post")):
                close(r[field],100*(pairs[f"{prefix}-{seed}"].mean(dtype="d")/reference-1))
        print("fresh raw vs fixed: 8/8, mean bias %.4f%%" % mean(r["before"] for r in records))

def check_controls():
    pairs = read("control-pairs")
    assert len(pairs)==32
    for name in ("products","physics"):
        records = read(name)
        assert len(records)==32 and len({r["owner"] for r in records})==1
        for scene in sorted({r["scene"] for r in records}):
            k = [r for r in records if r["scene"]==scene]
            p = [r for r in pairs if r["scene"]==scene]
            assert len(k)==16 and len(p)==8
            for i,r in enumerate(p):
                first,second = k[2*i:2*i+2]
                assert r["order"]==first["label"] and all("trans false" in v["wavefront"] for v in (first,second))
                a,b = sorted((first,second),key=lambda t:t["label"])
                assert a["label"]=="base" and b["label"]=="guard"
                assert a["source"]==b["source"] and a["flags"]==b["flags"]
                assert a["active"]==b["active"] and r["same_active"]
                assert (a["raw"]==b["raw"])==r["same"]
                assert (a["png"]==b["png"])==r["display_same"]
                for arm,v in (("base",a),("candidate",b)):
                    assert v["warm"]==sorted(v["hot"]["ms"])[2]==r[arm]
                close(r["change_pct"],100*(b["warm"]/a["warm"]-1))
                if scene=="phone_dark":
                    assert r["peak_code"]<=1 and abs(r["energy_pct"])<0.00056
                else:
                    assert r["same"] and r["display_same"] and r["peak_code"]==0
            print(scene, "8 pairs, median change %.4f%%" % median(r["change_pct"] for r in p))
    rep = read("phone-repeat")
    for kind,n in (("within-base",12),("across",32)):
        rows = [r for r in rep if r["pair"]==kind]
        assert len(rows)==n and max(r["peak"] for r in rows)==1 and max(r["pixels"] for r in rows)==5054

def check_startup():
    original = read("startup-first")
    control = {r["tag"]:r for group in ("physics","products") for r in read(group)}
    assert len(original)==len(control)==64
    for r in original:
        rec = control[r["tag"]]
        for k in ("warm","scene","label","raw","png","owner","active"):
            assert r[k]==rec[k]
        close(r["first"],rec["row"]["first_ms"])
    for name in ("plane","opaque","phone_dark","speaker_light"):
        group = read("startup-"+name)
        assert len(group)==24 and len({r["owner"] for r in group})==1
        for i in range(12):
            a,b = group[2*i:2*i+2]
            assert [a["label"],b["label"]]==(["guard","base"] if i%2 else ["base","guard"])
            assert a["scene"]==b["scene"]==name and a["seed"]==b["seed"]==SEEDS[(i//2)%2]
            assert a["active"]==b["active"]
            for r in (a,b):
                assert r["first"]>r["gpu_kernel"]>0 and r["metal_init"]>0
        print("first",name,"%.2f -> %.2f ms" % tuple(median(
            r["first"] for r in group if r["label"]==k) for k in ("base","guard")))

def check_tests(signed):
    reg = read("regression")
    assert [(r["label"],len(r["tests"]),r["exit"]) for r in reg]==[("base",1,101),("guard",1,0),("guard",7,0)]
    assert "left: 0" in reg[0]["summary"] and "right: 9" in reg[0]["summary"]
    assert len({r["host"] for r in reg})==1
    for r in reg:
        assert r["shader"]==read(r["label"]+"-gpu_bench")["shader"]
    coverage = read("coverage")
    assert len(coverage)==6
    for r in coverage:
        rate = 0 if r["label"]=="base" else {"one":0,"strip":27.6,"both":100}[r["scenario"]]
        assert r["mean"]==r["peak"]==0
        assert [float(t[1]) for t in r["active"]]==[rate]*(3 if rate else 1)
    for name in ("stack","stack-tests"):
        a,b,c,d = read(name)
        assert a["crates_tree"]==b["crates_tree"] and c["crates_tree"]==d["crates_tree"]
        assert c["shader"]==d["shader"]==read("stack-gpu_bench")["shader"]
        assert a["to_rev"]==c["to_rev"]==(HEAD if name=="stack-tests" else FIX)
    a,b = read("apply-check")
    assert a["patch"]==b["patch"]==[FIX,HEAD] and a["orders"]==b["orders"]==["first","last"]
    assert len(a["stages"])==8 and a["stages"][1].startswith("e89f5b49")
    assert b["stages"]==a["stages"][:1]+a["stages"][2:]
    s,g = read("stacked")
    assert s["owner"]==g["owner"] and [s["label"],g["label"]]==["stack","guard"]
    for k in ("flags","cap","source","raw","png","active"):
        assert s[k]==g[k]==signed["primary-02-guard-365"][k]

def main():
    assert sha(ROOT/"port/R15-candidate.bundle")=="ea8071a470ead2657771f17355996cb52b9a9ff469c9d45e2f494affd1545466"
    with np.load(E/"regions.npz",allow_pickle=False) as z:
        signed = check_frames(z)
        check_boards(z)
        check_raw(z,signed)
    check_controls()
    check_startup()
    check_tests(signed)
    print("OK | 34 frames, 159 crops, 17 raw/post pairs, 32 control pairs, 48 startup pairs, 6 black films, regression and stack")

if __name__=="__main__":
    main()
