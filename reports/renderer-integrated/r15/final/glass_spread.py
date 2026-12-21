"""Partition measured final-image error into mean-image and seed-dependent terms. No predicted result."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
D=Path(__file__).resolve().parent
ref=D.parents[1]/'r11/references/perfume_glass/common.npy'
def sha(path):
    with path.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(path):return json.loads(path.read_text())
key='perfume_glass'
lease=read(D/('lease-'+key+'.json'))
proof=read(D/'review/evidence.json')
assert proof['head']==lease['head'] and proof['owner']==lease['owner']
assert ' RETURN perfume_glass 0' in (D/'queue.log').read_text()
digest=sha(ref)
truth=np.load(ref,mmap_mode='r')
groups={}
for path in sorted((D/'stills'/key).glob('auto*/record.json')):
    v=read(path)
    src,=path.parent.glob('*.f32')
    assert v['reference']==digest and sha(src)==v['raw']
    assert v['head']==lease['head'] and v['owner']==lease['owner']
    groups.setdefault(v['cap'],[]).append((v,np.memmap(src,mode='r',dtype='<f4',shape=truth.shape)))
out=[]
for cap,group in sorted(groups.items()):
    assert sorted(v['seed'] for v,x in group)==[365,2027,7919]
    for tag,(x,y,u,v) in {'dark':(619,393,678,462),'right':(710,304,775,475),'reflection':(495,525,785,720)}.items():
        t=truth[y:v,x:u].astype('float64')
        a=np.stack([arr[y:v,x:u] for _,arr in group]).astype('float64')
        avg=a.mean(axis=0)
        mse=((a-t)**2).mean()
        mean_error=((avg-t)**2).mean()
        varying=((a-avg)**2).mean()
        assert np.isclose(mse,mean_error+varying,atol=1e-12)
        out.append(dict(region=tag,cap=cap,measured_spp_frame=np.mean([item['row']['avg_spp'] for item,arr in group]),mean_bias_pct=100*(a.mean()/t.mean()-1),mse=mse,mean_error=mean_error,seed_variation=varying,mean_error_share_pct=100*mean_error/mse))
        if tag=='dark':print(cap,*[round(out[-1][k],3) for k in ('measured_spp_frame','mean_bias_pct','mean_error_share_pct')])
with (D/'bottle/spread.csv').open('w') as fp:
    w=csv.DictWriter(fp,fieldnames=out[0],lineterminator='\n')
    w.writeheader();w.writerows(out)
