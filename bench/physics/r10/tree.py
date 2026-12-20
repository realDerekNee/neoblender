"""Switch the light tree in both engines on the same r3921 scenes. Diagnostic only."""
from hashlib import sha256
import sys
import numpy as np
from project import OUT
from compare import index, save
import recheck
from recheck import runner, paired, SEEDS
from exchange import PATCH, CANDIDATE


def run():
    runner.BIN=CANDIDATE
    runner.RENDERER=PATCH
    old=index(OUT/"separated/r5-extra-seeds.csv",("case","engine","seed"))
    recipe=dict(runner.draw()["r3921"],spp=1024)
    assert "cycles" not in recipe
    original=paired.settings
    rows=[]
    seeds=[]
    for enabled in (True,False):
        def settings(profile,bounces):
            return dict(original(profile,bounces),use_light_tree=enabled)
        paired.settings=settings
        images=[]
        for profile in ("product","control"):
            scene=dict(recipe,cycles=settings(profile,0))
            if "check" in sys.argv:
                print(profile,enabled,scene["cycles"]["sample_clamp_indirect"])
                continue
            images.append(recheck.replay({"r3921":scene},profile,SEEDS)["r3921"])
        if not images: continue
        on,off=images
        for i,name in enumerate(("cycles","r9","integrated")):
            for j,seed in enumerate(SEEDS):
                digest=sha256(on[i,j].tobytes()+off[i,j].tobytes()).hexdigest()
                prior=old["r3921",name,str(seed)]
                seeds.append(dict(use_light_tree=enabled,engine=name,seed=seed,mean=on[i,j].mean(),
                    control=off[i,j].mean(),digest=digest,same_as_default=digest==prior["digest"]))
                if enabled:
                    if not i: assert digest==prior["digest"]
                    assert abs(on[i,j].mean()-float(prior["mean"]))<1.e-7
                    assert abs(off[i,j].mean()-float(prior["control_mean"]))<1.e-7
            if not i: continue
            def change(k): return 100*(1-on[k].mean()/off[k].mean())
            def individual(k): return 100*(1-on[k].mean((1,2,3))/off[k].mean((1,2,3)))
            stats=recheck.summary(on[i],on[0],off[i],off[0])
            rows.append(dict(case="r3921",use_light_tree=enabled,engine=name,seeds=len(SEEDS),spp=1024,
                cycles_reduction_pct=change(0),neo_reduction_pct=change(i),
                gap_se_pp=(individual(i)-individual(0)).std(ddof=1)/np.sqrt(len(SEEDS)),**stats))
            print(enabled,name,change(0),change(i),stats["clip_gap_pp"],flush=True)
    if rows:
        save(OUT/"r3921-tree.csv",rows)
        save(OUT/"r3921-tree-seeds.csv",seeds)


if __name__=="__main__":
    run()
