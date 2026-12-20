"""Raise both renderers to 16k spp per seed for fixed-budget outliers."""
import csv, sys, json, numpy as np
from pathlib import Path
root = Path(sys.argv[1])
path = root/'high'
path.mkdir(exist_ok=True)
job = json.loads((root/'plan.json').read_text())
cases = ['r8446', 'r257', 'r1007', 'r8136']
job['cases'] = {k:dict(v,spp=16384) for k,v in job['cases'].items() if k.split('_')[0] in cases}
if len(sys.argv)==2:
    (path/'plan.json').write_text(json.dumps(job))
else:
    w = csv.writer(sys.stdout)
    w.writerow(['case','mean_pct','nrmse_pct'])
    for k in cases:
        def read(d):
            return np.mean([np.fromfile(d/(p+'.f32'), '<f4').astype(float)
                          for p in job['cases'] if p.startswith(k+'_')], axis=0)
        x, y = read(path/sys.argv[2]), read(path)
        w.writerow([k, 100*(x.mean()/y.mean()-1),100*np.linalg.norm(x-y)/np.linalg.norm(y)])
