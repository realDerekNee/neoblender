"""Single-seed diagnostics only. No unpaired clock used for acceptance."""
import numpy as np
from pathlib import Path
import json,csv,sys
from review_aov import read_film, read_aov
from metrics import score
D=Path(__file__).resolve().parent
rows=[]
for code,seed,refname in [('w',171,'water'),('p',73,'perfume_glass-small')]:
    ref=np.load(D/(refname+'.npy')).astype(float)
    base=D/'signals'/code/'0-meterb'
    for folder in [base,*sorted((D/'focus'/code).glob('*')), *sorted((D/'pilot3'/code).glob('*'))]:
        req=json.loads((folder/'request.json').read_text())
        js=json.loads((folder/'stats.json').read_text())
        assert js['seed']==seed
        x=read_film(folder)
        raw=read_aov(folder)[0]
        assert abs(score(x,ref)['noise_pct']-js['noise_pct'])<1e-8
        row=dict(scene=code,seed=seed,arm=folder.name,ticket=js['ticket'],cap=js['spp'],avg_spp=js['avg_spp'],noise_pct=js['noise_pct'],bias_pct=js['bias_pct'],worst_pct=js['worst_pct'],output=js['output'],api='Metal API Validation Enabled' in (folder/'log').read_text())
        for step,count,pixels in js['active']:
            if step in (256,320,1024):row['active_'+str(step)]=count
        for name,(a,b,c,d) in [('corner',(355,262,372,285)),('band',(355,285,372,360))] if code=='p' else [('cup',(160,60,320,180)),('shadow',(360,240,640,360))]:
            for label,value in [('raw',raw),('final',x)]:
                row[name+'_'+label+'_rmse']=np.sqrt(np.square((value-ref)[b:d,a:c]).mean())
        rows.append(row)
with (Path(sys.argv[1])/'screen.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
print(len(rows),'single-seed probes')
