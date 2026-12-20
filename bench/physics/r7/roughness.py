"""Use bench/fuzz from 0885ca34, with the R6 product transport on both sides."""
import sys, json, copy
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parents[1]
fuzz, out = (Path(p).resolve() for p in sys.argv[1:3])
sys.path[:0] = [str(here), str(fuzz)]
from scenes import hdr, frames
from profiles import BASE, SEEDS

def read(p):
    return json.loads(p.read_text())

out.mkdir(exist_ok=True,parents=True)
cases = read(fuzz/'r6/strong.json')
assert len(cases) == 26
base = read(here/'fuzz/19-directional.json')
for i in range(50,101,2):
    for family in ('front','back','metal','transmission'):
        if family=='metal':
            v = read(here/'fuzz/15-metal.json')['alloy']
            # Off-axis square emitter on a dark background exposes angular gain.
            from fixtures import lamp
            v['lights']=[lamp(1.7,0,2,1,50)]
            v['world']['strength']=.05
        else:
            side = 'back' if family=='transmission' else family
            v = copy.deepcopy(base['exit_'+side+'_150_94_100'])
        hero = v['objects']['hero']
        if family=='transmission':
            hero['node']='transmission'
            hero['material'].update(base_color=[.36,.64,.81],transmission=.88)
        hero['material']['roughness']=i*.01
        cases[f'{family}{i:03}']=dict(v,w=16,h=16,spp=2048,metres=1.)
job=dict(cycles=dict(BASE,glossy_bounces=8,blur_glossy=0,sample_clamp_indirect=0),cases={},reciprocity={})
for k,v in cases.items():
    if 'pattern' in v['world']:
        pattern=v['world']['pattern']
        (out/(pattern+'.hdr')).write_bytes(hdr(pattern))
    for taps in zip(*(frames(v,s,out) for s in SEEDS),strict=True):
        for seed,c in zip(SEEDS,taps):
            key=f"{k}_{c['seed']-seed}"
            job['cases'][key+'_'+str(seed)]=dict(c,frame_id=key,cycles=job['cycles'])
if len(sys.argv)==3:
    (out/'plan.json').write_text(json.dumps(job))
else:
    import csv
    assert read(out/'plan.json')==job
    rows=[]
    for k in cases:
        def mean(d):
            return np.mean([np.fromfile(d/(name+'.f32'),'<f4').astype(float) for name in job['cases']
                            if name.startswith(k+'_')],axis=0)
        y=mean(out)
        row=dict(case=k,cycles=y.mean())
        for arg in sys.argv[3:]:
            x=mean(out/arg)
            assert np.isfinite(x).all() and y.mean()>0
            row[arg+'_mean_pct']=100*(x.mean()/y.mean()-1)
            row[arg+'_nrmse_pct']=100*np.linalg.norm(x-y)/np.linalg.norm(y)
        rows.append(row)
    w=csv.DictWriter(sys.stdout,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
