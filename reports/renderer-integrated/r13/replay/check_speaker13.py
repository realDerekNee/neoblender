"""Recompute the chunk outlier guard over the actual archived EXR pixels, without rendering."""
import sys
import numpy as np
from pathlib import Path
import csv, json
import lane13 as l
root=l.o/'references/speaker_light'
def main():
    import OpenEXR
    rows=[]
    files=sorted((root/'chunks').glob('*.exr'))
    assert len(files)==16
    for p in files:
        x=OpenEXR.File(str(p)).channels()['RGBA'].pixels
        assert np.isfinite(x).all() and x.dtype==np.float32 and x.shape==(720,1280,4)
        offset=int(p.name.split('_')[1])
        block=l.read(root/f'part-{offset//1024*1024:05d}.json')
        assert block['hashes'][p.name]==l.digest(p)
        rgb=x[:,:,:3]
        rows.append(dict(offset=offset,rgba_mean=float(x.mean()),rgb_mean=float(rgb.mean()),alpha=float(x[:,:,3].mean()),
                         dark_pixels=int((rgb.max(axis=2)==0).sum()),max_rgb=float(rgb.max()),seconds=block['seconds'],
                         source=block['head'],sha256=l.digest(p)))
    values=[r['rgba_mean'] for r in rows]
    med=float(np.median(values))
    limit=.002*abs(med)+.0001
    for r in rows:
        delta=r['rgba_mean']-med
        r.update(median=med,delta_pct=100*delta/med,tolerance_pct=100*limit/med,passed=abs(delta)<=limit)
    with (root/'first16.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    print('MED',med,'limit pct',100*limit/med)
    for r in rows:print(r['offset'],round(r['delta_pct'],4),r['dark_pixels'],round(r['max_rgb'],3),r['passed'])
if __name__=='__main__':main()
