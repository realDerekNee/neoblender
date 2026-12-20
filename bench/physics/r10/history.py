"""Bisect on stock first-parent sources. Backport the measurement hook only."""
import json
import sys
import subprocess as sp
from project import HERE, WORK, OUT, SRC, REV, ROOT, PROBE, AUDIT, sha, snapshot, instrument, compile_probe

# 9d302e63 and 2198307c use an invalid transport field. The first
# compilable R8 snapshot is 85240dbd. Do not ascribe their combination
# to an individual patch without a matching isolated comparison.
STEPS=["8cc86471","8cc86471+exit","23e49f4a","d6a37f00","3f07873c","12ad3ac0","c02cd7cd","85240dbd"]
STORE=WORK/"history"
CRATE="crates/neoblender-render"


def build(names):
    STORE.mkdir(parents=True,exist_ok=True)
    f=OUT/"history.json"
    old=json.loads(f.read_text()) if f.exists() else {}
    for h in names:
        base=h.split("+")[0]
        revision=sp.check_output(["git","rev-parse",base],text=True).strip()
        target=STORE/h
        if target.is_file() and old.get(h,{}).get("sha")==sha(target): continue
        d=STORE/("src-"+h)
        if not (d/"Cargo.toml").exists():snapshot(d,revision)
        source=d/CRATE/"src/pathtracer.rs"
        manifest=d/CRATE/"Cargo.toml"
        if "pub fn arm_linear_capture" not in source.read_text():
            stock=(SRC/CRATE/"src/pathtracer.rs").read_text()
            i=stock.index("    let image = to_image(opts, w, h, &final_hdr);")
            j=stock.index("\npub(crate) fn display_hdr(",i)
            marker="    (to_image(opts, w, h, &final_hdr), stats)\n}\n"
            text=source.read_text()
            assert text.count(marker)==1
            source.write_text(text.replace(marker,stock[i:j]))
            text=manifest.read_text()
            assert "bench-linear" not in text
            manifest.write_text(text.replace("[features]","[features]\nbench-linear = []"))
        if not (d/CRATE/"examples/audit10.rs").exists():instrument(d)
        assert sha(d/CRATE/"examples/audit10.rs")==sha(WORK/"probe/instrument.rs")
        adapted=h in ("3f07873c","12ad3ac0")
        if adapted:
            # These intermediate merges do not compile on macOS on their own.
            # Backport only the missing last argument from c02cd7cd. No prepared
            # (SSS) scene is involved in this diagnostic cohort.
            file=d/CRATE/"src/pathtracer/prepared.rs"
            expected=sp.check_output(["git","show","c02cd7cd:"+CRATE+"/src/pathtracer/prepared.rs"])
            assert file.read_bytes().replace(b"            None, // Prepared renders never join independent caustic films.\n", b"")==expected.replace(b"            None, // Prepared renders never join independent caustic films.\n", b"")
            file.write_bytes(expected)
        if h=="8cc86471+exit":
            # The original branch predates use_directional(c). Keep its own
            # flag access and perform the same early return as R13.
            file=d/CRATE/"src/metal_pt.metal"
            oldsrc=sp.check_output(["git","show",base+":"+CRATE+"/src/metal_pt.metal"],text=True)
            key="inline float exit_layer(thread const Closure &c, uint kind, float3 wo) {"
            assert oldsrc.count(key)==1
            file.write_text(oldsrc.replace(key,key+"\n    if (c.directional) return 1.f;"))
        for src in d.glob("crates/*/src/lib.rs"): src.touch()
        (d/CRATE/"build.rs").touch()
        compile_probe(revision,d,target)
        old[h]=dict(commit=revision,diagnostic=h.endswith("+exit"),host_compile_fix="c02cd7cd:prepared:last-None" if adapted else None,sha=sha(target),shader=sha(d/CRATE/"src/metal_pt.metal"))
        f.write_text(json.dumps(old,indent=2)+"\n")


def run():
    import numpy as np
    from isolate import metal,runner,LEGACY
    sys.path.insert(0,str(HERE))
    from compare import save,read
    from recheck import replay,summary
    from isolate import SEEDS
    cases=runner.draw()
    data=json.loads((OUT/"history.json").read_text())
    rows=[]
    for key,profile in (("r5","product"),("r6","product6")):
        failures=[r["case"] for r in read(OUT/(key+"-vs-r9.csv")) if r["move"] in ("lost","gained")]
        sample={k:dict(cases[k],spp=1024) for k in failures}
        control="control" if key=="r5" else "control6"
        baselines={}
        images={}
        for role in (control,profile):
            baselines[role]=replay(sample,role,SEEDS)
            ref=None
            for rev,b in [("r9",LEGACY)]+[(s,STORE/s) for s in STEPS if s in data]+[(REV[:8],AUDIT/PROBE),("c865bcca",AUDIT/"pc865bccadd")]:
                if rev in data:assert sha(b)==data[rev]["sha"]
                new=metal(b,{},sample,role)
                images[rev,role]=new
                if ref is None: ref=new
                for k,im in new.items():
                    a,b0=im.mean(0),ref[k].mean(0)
                    scores=summary(im,baselines[role][k][0],images[rev,control][k],baselines[control][k][0])
                    rows.append(dict(case=k,profile=role,revision=rev,mean=a.mean(),vs_r9=100*(a.mean()/b0.mean()-1),**scores,
                                     nrmse_vs_r9=100*np.linalg.norm(a-b0)/np.linalg.norm(b0),
                                     peak=im.mean(3).max(),seed233=im[0].mean(),seed9941=im[1].mean()))
                print(rev,role,[(r["case"],round(r["vs_r9"],4)) for r in rows[-len(sample):]],flush=True)
                save(OUT/"history.csv",rows)


if __name__=="__main__":
    if sys.argv[1:2]==["build"]: build(sys.argv[2:] or STEPS)
    else:run()
