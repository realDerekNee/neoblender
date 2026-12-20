"""Single-factor replay of the two remaining R6 status changes. Never shipped."""
from pathlib import Path
import sys
import numpy as np
from project import WORK, OUT, AUDIT, sha, compile_probe, snapshot, instrument
from compare import save
from exchange import PATCH, CANDIDATE
from isolate import runner, LEGACY, metal

VARIANT=WORK/"before-null-roulette"
CHANGES=[
    ("return (FC_HAS_VOLUME && FC_HAS_TRANSPARENT && mis_distance > 0.f ? transparent : bounce) > 1u;",
     "return bounce > 1u;"),
    ("if (FC_HAS_VOLUME && rr && !survive_surface(tp, s, interval_mass)) break;", ""),
    ("if ((FC_HAS_VOLUME || P.limits.w) && rr && !survive_surface(st.tp, s, interval_mass)) {",
     "if (P.limits.w && rr && !survive_surface(st.tp, s, interval_mass)) {"),
]


def build():
    root=WORK/"roulette-control"
    if not (root/"Cargo.toml").is_file():
        snapshot(root,PATCH)
        instrument(root)
    path=Path("crates/neoblender-render/src/metal_pt.metal")
    text=(WORK/"p9256147e26-probe"/path).read_text()
    for a,b in CHANGES:
        assert text.count(a)==1,a
        text=text.replace(a,b)
    (root/path).write_text(text)
    compile_probe(PATCH,root,VARIANT)


def run():
    pool=runner.draw()
    rows=[]
    for group,names,old,variant in [
            ("mirror",["r4324","r5060","r2427","r6539"],LEGACY,{"NB_PHYSICS_CONNECT":"0"}),
            ("survival",["r3578","r9420","r4456","r231"],VARIANT,{})]:
        sample={k:dict(pool[k],spp=1024) for k in names}
        for label,binary,opts in [("r9",LEGACY,{}),("candidate",CANDIDATE,{}),("control",old,variant)]:
            frames=metal(binary,opts,sample,"product6")
            if label=="r9": baseline=frames
            if label=="candidate": final=frames
            for k,x in frames.items():
                def diff(y): return 100*np.linalg.norm(x-y)/np.linalg.norm(y)
                err=diff(baseline[k])
                delta=diff(final[k]) if label!="r9" else None
                rows.append(dict(group=group,case=k,engine=label,binary=sha(binary),mean=x.mean(),
                    vs_r9_pct=err,vs_candidate_pct=delta))
                print(k,label,err,delta,flush=True)
    save(OUT/"paths.csv",rows)


if __name__=="__main__":
    if "build" in sys.argv: build()
    else: run()
