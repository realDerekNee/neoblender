"""Post hoc ROI diagnostics. Never used to tune the gate."""
from pathlib import Path
from PIL import Image
import csv,hashlib,json,numpy as np
out=Path(__file__).resolve().parent
root=out.parent
png=root/'references/perfume_glass/common.png'
ref=np.asarray(Image.open(png).convert("RGB"),np.int32)
Y,X=np.indices(ref.shape[:2])
bottle=(X>=505)&(X<775)&(Y>=232)&(Y<525)
edge=bottle & ((X<550)|(X>=710)|(Y<304)|(Y>=475))
reflection=(X>=495)&(X<785)&(Y>=525)
rows=[]
for p in sorted((root/'stills').glob('perfume_glass-*/result.json')):
    meta=json.loads(p.read_text())
    assert hashlib.sha256(png.read_bytes()).hexdigest()==meta['ref_sha256']
    q=Path(meta['row']['png'])
    assert hashlib.sha256(q.read_bytes()).hexdigest()==meta['png_sha256']
    a=np.asarray(Image.open(q).convert('RGB'),np.int32)
    d=(a-ref)
    err=(d*d).sum(axis=-1)
    for name,m in [('rim',edge),('center',bottle&~edge),('reflection',reflection),('other',~(bottle|reflection))]:
        rows.append(dict(trial=p.parent.name,region=name,pixels=m.sum(),area_pct=100*m.mean(),
                         squared_error_pct=100*err[m].sum()/err.sum(),outliers=(abs(d[m]).max(axis=-1)>24).sum(),
                         mean_shift=d[m].mean()))
with (out/'regions.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
