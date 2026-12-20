"""Counterfactuals for changes in the estimator's variance, separate from the exit correction."""
import json
import sys
from project import AUDIT, WORK, OUT, sha, compile_probe, snapshot, instrument
from compare import read, save

BASE="c865bccadd46fb34dcd4595cec03fd5fd69ec7aa"
PREFIX="crates/neoblender-render/"
EDIT={
    "distance":("src/metal_pt.metal","bool paired = P.precise_hit != 0u && P.n_sel == P.n_lights && P.n_sel <= MAX_LOCAL_LIGHTS;","bool paired = false;"),
}


def build(names):
    for name in names:
        root=WORK/("variant-"+name)
        if not (root/"Cargo.toml").is_file():
            snapshot(root,BASE)
            instrument(root)
        file,old,new=EDIT[name]
        path=root/PREFIX/file
        text=(WORK/"pc865bccadd-probe"/PREFIX/file).read_text()
        assert text.count(old)==1
        path.write_text(text.replace(old,new))
        (root/PREFIX/"src/lib.rs").touch()
        (root/PREFIX/"build.rs").touch()
        compile_probe(BASE,root,WORK/name)


def run(names):
    import numpy as np
    from isolate import runner,metal,LEGACY
    pool=runner.draw()
    rows=[]
    for key,profile in [("r5","product"),("r6","product6")]:
        delta=[r for r in read(OUT/(key+"-vs-r9.csv")) if r["move"] in ("lost","gained")]
        sample={r["case"]:dict(pool[r["case"]],spp=1024) for r in delta}
        for role in (["control",profile] if key=="r5" else [profile]):
            frames={}
            for label,binary in [("r9",LEGACY),("exit",AUDIT/"pc865bccadd")]+[(n,WORK/n) for n in names]:
                data=metal(binary,{},sample,role)
                frames[label]=data
                for k,x in data.items():
                    def error(b):return 100*np.linalg.norm(x-b)/np.linalg.norm(b)
                    rows.append(dict(case=k,profile=role,build=label,mean=x.mean(),peak=x.mean(3).max(),
                        vs_r9=error(frames["r9"][k]),vs_exit=error(frames["exit"][k]) if "exit" in frames else None,
                        binary=sha(binary)))
                print(role,label,[(r["case"],round(r["vs_r9"],4)) for r in rows[-len(sample):]],flush=True)
    save(OUT/("proposal-"+"-".join(names)+".csv"),rows)


if __name__=="__main__":
    (build if sys.argv[1]=="build" else run)(sys.argv[2:])
