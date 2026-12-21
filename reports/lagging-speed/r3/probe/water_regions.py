"""Diagnostic masks come from the independent 256-sample moment capture."""
from pathlib import Path
import os, csv, hashlib, json
import numpy as np

data=Path(os.environ["R3_DATA"])
out=Path(os.environ["R3_OUT"])
shape=(360,640)
def errors(folder):
    count=np.fromfile(folder/"a.bin",dtype="<f4").reshape(*shape,4).astype(float)[...,3]
    color=np.fromfile(folder/"c.bin",dtype="<f4").reshape(*shape,4).astype(float)
    mean=(color[...,:3] @ [0.2126,0.7152,0.0722])/count
    return np.sqrt(np.maximum(0.,(color[...,3]/count-mean**2)/(count-1)))
images=sorted((data/"signals/w").glob("*-meter*"))
assert len(images)==3
rare=np.maximum.reduce([errors(p) for p in images])>.1
assert rare.sum()==130
y,x=np.indices(shape)
regions={"rare":rare,"rest":~rare,"peak":(y>=60)&(y<180)&(x>=160)&(x<320),
         "shadow":(y>=240)&(x>=360),"all":np.ones(shape,bool)}
ref=np.load(data/"water.npy",allow_pickle=False).astype(float)
rows=[]
for test in ("gate","matched"):
    for f in sorted((data/test/"w").glob("*/stats.json")):
        item=json.loads(f.read_text())
        folder=f.parent
        film,=folder.glob("*.f32")
        assert hashlib.sha256(film.read_bytes()).hexdigest()==item["output"]
        sq=(np.fromfile(film,dtype="<f4").reshape(*shape,3)-ref)**2
        assert np.isfinite(sq).all()
        arm=folder.name[0] if folder.name[0].isupper() else "Cycles"
        for label,mask in regions.items():
            rows.append(dict(test=test,arm=arm,name=folder.name,seed=item["seed"],
                             region=label,pixels=mask.sum(),rmse=np.sqrt(sq[mask].mean()),
                             pct=100*sq[mask].sum()/sq.sum(),linear=item["output"]))
with (out/"water-parts.csv").open("w") as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
for test,arm in sorted({(r["test"],r["arm"]) for r in rows}):
    print(test,arm,"mean RMSE",
          *(round(np.mean([r["rmse"] for r in rows if r["test"]==test
                         and r["arm"]==arm and r["region"]==label]),6) for label in regions),
          "share",round(np.mean([r["pct"] for r in rows if r["test"]==test
                         and r["arm"]==arm and r["region"]=="rare"]),3))
