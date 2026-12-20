"""Two transparent surfaces may be traversed even with no real scattering allowed."""
import sys, json, csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fixtures import mat, plane, scene
from profiles import BASE,PROFILES
root=Path(sys.argv[1])
root.mkdir(exist_ok=True,parents=True)
if len(sys.argv)==2:
    surfaces=dict(a=plane(.5,mat(alpha=0)),b=plane(0,mat(alpha=0)))
    v=scene(surfaces,env=1,spp=32,w=16,h=16)
    cases={f'alpha{k}':dict(v,cycles=dict(transparent_max_bounces=k,max_bounces=0),seed=233,expect_black=k<2)
           for k in (0,1,2,8)}
    job=dict(profile='product',cycles=dict(BASE,**PROFILES['legacy']),cases=cases,reciprocity={})
    (root/'plan.json').write_text(json.dumps(job))
else:
    w=csv.writer(sys.stdout)
    w.writerow(['k','cycles',*sys.argv[2:]])
    for k in (0,1,2,8):
        def read(d):
            x=np.fromfile(root/d/f'alpha{k}.f32','<f4')
            assert x.size==768 and np.all(x==float(k>=2)), (k,d,x.mean())
            return x.mean()
        w.writerow([k,read('.'),*[read(d) for d in sys.argv[2:]]])
