"""Factor the R6 r1007 scene into transport and coordinate controls."""
from pathlib import Path
import json, sys, copy, csv
import numpy as np

source,root=map(Path, sys.argv[1:3])
root.mkdir(exist_ok=True)
job=json.loads((source/'high/plan.json').read_text())
v=job['cases']['r1007_0_233']
cases={}
for name in ['original','nobox','bare','floor','noworld','noarea','scale','point','big']:
    c=copy.deepcopy(v)
    c.update(frame_id=name, spp=8192)
    if name in ['nobox','bare','floor']:
        del c['objects']['side']
    if name=='bare':
        del c['objects']['floor']
    if name=='floor':
        del c['objects']['hero']
    if name=='noworld':
        c['world']['strength']=0.
    if name=='noarea':
        c['lights']=[]
    light=c['lights'][0] if c['lights'] else None
    if name=='scale':
        c.update(units='meters',metres=1.)
        def meters(x):
            return [a*.001 for a in x]
        for obj in c['objects'].values():
            obj['vertices']=[meters(p) for p in obj['vertices']]
        for key in ['target','position']:
            c['camera'][key]=meters(c['camera'][key])
            light['kind'][key]=meters(light['kind'][key])
        light['kind']['size']=meters(light['kind']['size'])
        light['energy']*=1e-6
    if name=='big':
        light['kind']['size']=[400.,400.]
    if name=='point':
        light['kind']={'type':'point','position':light['kind']['position'],'radius':0.}
        light['energy']*=4
    cases[name]=c
job['cases']=cases
if len(sys.argv)==3:
    (root/'plan.json').write_text(json.dumps(job))
    sys.exit()
assert job==json.loads((root/'plan.json').read_text())
w=csv.writer(sys.stdout)
w.writerow(['case','cycles']+[d+'_pct' for d in sys.argv[3:]])
for name in cases:
    def mean(d):
        x=np.fromfile(root/d/(name+'.f32'),'<f4')
        assert x.size==768 and np.isfinite(x).all()
        return float(x.mean())
    y=mean('.')
    w.writerow([name,y,*[100*(mean(d)/y-1.) for d in sys.argv[3:]]])
