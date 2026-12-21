"""Pair the patched CPU diagnostic with each unmodified Metal buffer from the original ticket."""
from pathlib import Path
import numpy as np
import subprocess as sp
import csv,json
r=Path(__file__).resolve().parent
for name in ['outputs.sha256','cpu.sha256']:
    sp.run(['shasum','-a256','--quiet','-c',r/name],check=True)
sp.run(['git','apply','--check',r/'intrinsic-energy.patch'],check=True)
def pixels(path,fmt):
    x=np.fromfile(path,dtype=fmt).astype(float)
    assert np.isfinite(x).all()
    return x
rows=[]
for v in csv.DictReader((r/'variants.csv').open()):
    name=v['variant']
    def load(suffix,fmt):
        a,b,c=[pixels(r/d/f'{name}-{dev}.{suffix}',fmt) for d,dev in [('pairs','metal'),('pairs','cpu'),('isolated','cpu')]]
        return a,b,c
    gpu,orig,cpu=load('rgba','u1')
    x,y,z=load('f32','<f4')
    def db(u):return 10*np.log10(255**2/max(np.mean(np.square(u-gpu)),1e-12))
    assert abs(float(v['rgba_psnr'])-db(orig))<1e-10
    rows.append(dict(variant=name,base_db=db(orig),patch_db=db(cpu),delta_db=db(cpu)-db(orig),
        before_linear_rmse=np.mean((x-y)**2)**.5,patched_linear_rmse=np.mean((x-z)**2)**.5,
        before_linear_delta=(y.mean()/x.mean()-1)*100,patched_linear_delta=(z.mean()/x.mean()-1)*100,
        unchanged=bool(np.array_equal(z,y) and np.array_equal(cpu,orig))))
    print(name,'%.2f %.2f %.3f %.3f'%(db(orig),db(cpu),rows[-1]['before_linear_delta'],rows[-1]['patched_linear_delta']))
with (r/'compare.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader();w.writerows(rows)
