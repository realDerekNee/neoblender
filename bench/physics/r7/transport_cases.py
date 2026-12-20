"""Generate paired inputs and verify that consecutive scenes keep separate budgets."""
import json, sys, csv
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fixtures import build
from profiles import BASE, PROFILES

root=Path(sys.argv[1])
root.mkdir(exist_ok=True,parents=True)
cases=build()['cases']
source=dict(BASE, **PROFILES['legacy'])
tests={
    'area': [dict(sample_clamp_direct=0.03125),dict(sample_clamp_direct=0.)],
    'clamp100': [dict(sample_clamp_indirect=i) for i in (0., 1., 10., 100.)],
    'glass': [dict(max_bounces=i) for i in (0,1,2,12)] + [dict(transmission_bounces=i) for i in (0,1,2)],
    'bounce': [dict(caustics_reflective=i) for i in (True,False)] +
              [dict(glossy_bounces=0),dict(diffuse_bounces=0),dict(blur_glossy=0.),dict(blur_glossy=2.)],
    'port60': [dict(caustics_refractive=i, blur_glossy=0.) for i in (True,False)],
    'scatter': [dict(volume_bounces=i) for i in (0,1,3)],
}
job=dict(profile='product',cycles=source,cases={},reciprocity={})
for k,items in tests.items():
    for i,v in enumerate(items):
        job['cases'][k+str(i)] = dict(cases[k],w=24,h=16,spp=2048,seed=233,cycles=v)
job['cases']['port601']['expect_black']=True
job['cases']['area2']=job['cases']['area0']
if len(sys.argv)==2:
    (root/'plan.json').write_text(json.dumps(job))
    j=dict(job,cases={k:v for k,v in job['cases'].items() if not k.startswith('scatter')})
    (root/'ref.json').write_text(json.dumps(j))
    sys.exit()
w=csv.writer(sys.stdout)
w.writerow(['name','changes','cycles',*sys.argv[2:]])
for k,v in job['cases'].items():
    def read(p):
        a=np.fromfile(p/(k+'.f32'),'<f4')
        assert a.size==24*16*3 and np.isfinite(a).all()
        return float(a.mean())
    w.writerow([k,json.dumps(v['cycles']),read(root) if not k.startswith('scatter') else '',*[read(root/d) for d in sys.argv[2:]]])
for d in sys.argv[2:]:
    def raw(k):
        return (root/d/(k+'.f32')).read_bytes()
    assert raw('area0')==raw('area2')
    for a,b in [('area0','area1'),('clamp1000','clamp1001'),('glass0','glass3'),('glass4','glass6'),
                ('bounce0','bounce1'),('bounce0','bounce2'),('bounce0','bounce3'),('bounce4','bounce5'),
                ('port600','port601'),('scatter0','scatter1'),('scatter1','scatter2')]:
        assert (raw(a)==raw(b))==d.startswith('strict'), (d,a,b)
