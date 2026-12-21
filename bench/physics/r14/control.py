"""Orthogonal controls. Neither removing the clamp nor changing integration settings is a proposed fix."""
from sample import *
def main(only=""):
    lease()
    state()
    rows=[]
    prior=[]
    if only:
        with (D/"controls.csv").open() as f:prior=[r for r in csv.DictReader(f) if not r["test"].startswith(only)]
    for name,labels,modify,seeds,cap,ui,pad in [
       ("unclamped",[1,2],{1:"0.0"},SEEDS,320,0,0),
       ("unclampedEarly",[1,2],{1:"0.0"},SEEDS,320,.003,22),
       ("padWide",[0,7],{},SEEDS[:3],320,.003,50),
       ("padFixed",[0],{},SEEDS[:3],320,0,22),
       ("stackMore",[7],{},SEEDS[3:],320,.003,22),
       ("stackMoreFixed",[7],{},SEEDS[3:],320,0,0),
       *[(f"t{d}",[0],{6:str(d)},SEEDS[:3],640,0,0) for d in (0,1,2,3,4,5,6,7,8,12)],
       *[(f"d{d}",[0],{5:str(d)},SEEDS[:3],640,0,0) for d in (0,1,2,3)],
       *[(f"g{d}",[0],{4:str(d)},SEEDS[:3],640,0,0) for d in (0,1,2,3)],
    ]:
        if only and not name.startswith(only):continue
        params=T.split(",")
        for k,v in modify.items():params[k]=v
        transport=",".join(params)
        for i in labels:
            imgs=launch(i,cap,seeds,ui,1,pad,transport,raw=True)
            for seed,img in zip(seeds,imgs):
                rows.append(dict(test=name,step=i,seed=seed,cap=cap,ui=ui,pad=pad,transport=transport,**stats(img)))
            print(name,i,imgs.mean(),flush=True)
            save(D/"controls.csv",prior+rows)
    state()
    lease()
if __name__=="__main__":main(*sys.argv[1:])
