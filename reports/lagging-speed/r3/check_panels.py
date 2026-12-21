"""Check repeated pixels, displayed input digests and scores using only exported R3 files."""
import csv, sys
from pathlib import Path
import numpy as np
from PIL import Image
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
views={'inside':(293,174,351,244),'edge':(346,137,397,246),'reflection':(247,258,393,360),'corner-band':(346,257,385,360)}
def csvrows(p):
    with (root/(p+'.csv')).open() as f:return list(csv.DictReader(f))
def verify(tag):
    cells=csvrows(tag+'-display')
    seeds=list(dict.fromkeys(r['seed_row'] for r in cells))
    names=list(dict.fromkeys(r['version'] for r in cells))
    assert names[0]=='Ref 8192' and seeds==['73','389','607']
    n=len(names)
    assert len(cells)==n*len(seeds)
    rows=csvrows(tag+'-parts')
    src={r['run']:r['linear_sha'] for r in csvrows('frames') if r['batch']==tag and r['code']=='p'}
    assert all(src[r['name']]==r['linear'] for r in rows)
    count=0
    for name,(l,t,r,b) in views.items():
        img=np.asarray(Image.open(root/(tag+'-'+name+'.png')).convert('RGB'))
        w=2*(r-l);h=2*(b-t)
        assert img.shape==(31+len(seeds)*(h+8),50+n*(w+8),3)
        for j,seed in enumerate(seeds):
            y=31+j*(h+8)
            for i,version in enumerate(names):
                x=50+i*(w+8)
                tile=img[y:y+h,x:x+w]
                px=tile[::2,::2]
                assert np.array_equal(tile,px.repeat(2,0).repeat(2,1))
                c=cells[j*n+i]
                assert c['seed_row']==seed and c['version']==version
                if not i:
                    ref=px.astype(float)
                    continue
                selected=[q for q in rows if Path(c['source']).parent.name==q['name']]
                assert selected and all(c['display_sha']==q['display'] for q in selected)
                for q in selected:
                    a,z,u,v=map(int,[q[k] for k in ('x','y','u','v')])
                    if l<=a<u<=r and t<=z<v<=b:
                        err=abs(px-ref)[z-t:v-t,a-l:u-l]
                        assert np.isclose(err.mean(),float(q['mae']),rtol=0,atol=1e-10)
                        assert (err.max(-1)>24).sum()==int(q['off24'])
                        count+=1
    assert count == 12*(n-1)*len(seeds)
    print(tag,n*len(seeds)*len(views),'2x cells,',count,'local MAE and outlier checks')
if __name__=='__main__':
    panels={p.name.split('-parts')[0] for p in root.glob('*-parts.csv') if p.name!='water-parts.csv'}
    assert panels=={p.name.split('-display')[0] for p in root.glob('*-display.csv')}
    for tag in sorted(panels):
        verify(tag)
