from pathlib import Path
import sys,csv,re
import numpy as np
sys.path.insert(0,'.integrate/rr15')
import delivery13 as a,lane13 as l,proof13 as p
r=Path(__file__).resolve().parent
a.verify()
lease=l.read(r/'lease-window.json')
q=(r/'queue.log').read_text().splitlines()
assert [x.split()[1:3] for x in q]==[[v,'window'] for v in ('REQUEST','TAKE','END','RETURN')]
assert q[-1].endswith(' 0') and lease['exclusive'] and lease['head']==a.f.FROZEN
assert all(s.split()[-1]==lease['owner'] for s in q[1:3])
assert 0<int(q[2].split()[0])-int(q[1].split()[0])<lease['limit']<=570
t=r/'pairs'
req,msg=p.verify_job(t,lease)
proof=l.read(t/'receipt.json')
assert proof['owner']==lease['owner'] and proof['program']==req['program']
assert len(proof['files'])==92 and all(l.digest(t/name)==sha for name,sha in proof['files'].items())
def save(name,items):
    with (r/name).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=items[0],lineterminator='\n')
        w.writeheader()
        w.writerows(items)
rows=[];points=[]
for key,spp,depth in re.findall(r'^WINDOW (\S+) cpu (\d+) (\d+)$',msg,re.M):
    assert f'WINDOW {key} metal {spp} {depth}' in msg
    def load(dev,suf):
        raw=suf=='f32'
        x=np.fromfile(t/f'{key}-{dev}.{suf}',dtype='<f4' if raw else 'u1').reshape(45,61,3 if raw else 4).astype(float)
        assert np.isfinite(x).all()
        return x
    cpu,gpu=(load(dev,'rgba') for dev in ['cpu','metal'])
    x,y=(load(dev,'f32') for dev in ['cpu','metal'])
    assert np.array_equal(cpu[:,:,3],gpu[:,:,3])
    e=((cpu-gpu)**2).sum(axis=2)
    order=e.ravel().argsort()[::-1]
    a1,a2=np.unravel_index(order[0],e.shape)
    row=dict(variant=key,spp=spp,max_depth=depth,rgba_psnr=10*np.log10(255**2/max(e.mean()/4,1e-12)),
        linear_rmse=float(np.sqrt(np.square(x-y).mean())),linear_mean_cpu=x.mean(),linear_mean_gpu=y.mean(),
        top_px_fraction=e.max()/e.sum(),top10_fraction=e.ravel()[order[:10]].sum()/e.sum(),count_delta_gt_16=(np.abs(cpu-gpu).max(axis=2)>16).sum(),
        peak_x=37+a2,peak_y=29+a1)
    rows.append(row)
    for i in order[:10]:
        u,v=np.unravel_index(i,e.shape)
        points.append(dict(variant=key,x=37+v,y=29+u,rgba_squared_error=e[u,v],cpu=str(cpu[u,v].tolist()),metal=str(gpu[u,v].tolist()),linear_cpu=str(x[u,v].tolist()),linear_metal=str(y[u,v].tolist())))
assert len(rows)==23
save('variants.csv',rows)
save('outliers.csv',points)
for row in rows: print(row['variant'],round(row['rgba_psnr'],2),round(100*row['top10_fraction'],1),row['count_delta_gt_16'],row['peak_x'],row['peak_y'])
