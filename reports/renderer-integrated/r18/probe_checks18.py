"""Diagnostic references are single-ticket. Keep them out of the scored rows."""
from pathlib import Path
import json,csv,hashlib,math,shutil
r=Path(__file__).resolve().parent
e=r/'evidence'
read=lambda f:json.loads(f.read_bytes())
assert __debug__ and shutil.disk_usage(r).free>4*2**30
rows=[]
def pair(label,stage):
    d=e/label
    receipt=read(d/'manifest.json')
    assert receipt['rc']==0 and read(d/'continuous.json')['errors']==[]
    exe=read(r/f'builds/{stage}.json')
    for i,seed in enumerate((17431,7927),1):
        q=read(d/f'quality-{i}.json')
        ref=read(d/f'reference-{i}.json')
        assert q['tree']==exe['tree'] and q['owner']==receipt['owner'] and exe['sha256']['instanced']==q['binary']
        assert q['uniform'] and q['diagnostic'] and q['seed']==seed and q['stage']==stage
        assert q['reference']==ref['target']==read(d/'reference-1.json')['target']
        assert ref['owner']==q['owner'] and ref['seed']==[233,9941] and not ref['cached']
        assert q['cap']==12 and set(q['budgets'].values())=={12} and q['quality']==False
        assert q['source']['sha256']==ref['source']
        if label=='guideProbe':
            pol=read(d/f'policies-{i}.json')
            planes=pol['planes']
            assert pol['ref']==ref['target'] and pol['owner']==receipt['owner'] and pol['seed']==seed
            for name in ['upBase','up362']:
                p=read(r/f'builds/{name}.json')
                assert planes[name]['tree']==p['tree'] and planes[name]['executable']==p['sha256']['instanced']
            assert planes['sent']['differs']==planes['up362']['differs']==0
            assert all(not z['passed'] for z in planes.values())
            stats=[(k,z['metrics'],z['sha'],z['mae'],z['differs']) for k,z in planes.items()]
        else:stats=[(stage,q['neo'],q['neo_raw'],'','')]
        for n,v,h,mae,mx in stats+[('cycles',q['cycles'],q['cy_raw'],'','')]:
            assert all(math.isfinite(v[k]) for k in ('noise_pct','bias_pct','worst_pct'))
            clock='' if label=='guideProbe' else q['cy_warm' if n=='cycles' else 'warm']
            rows.append(dict(label=label,owner=q['owner'],seed=seed,mode=n,warm_ms=clock,noise=v['noise_pct'],bias=v['bias_pct'],rgb=v['worst_pct'],vs_current_mae=mae,vs_current_max=mx,sha=h,target=q['reference']))
for label,stage in [('uniformBefore','upBase'),('uniformNew','up362'),('guideProbe','aovProbe')]:
    pair(label,stage)
with (r/'uniform.csv').open('w') as fp:
    out=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
for z in rows:
    if z['label']=='guideProbe':print(z['seed'],z['mode'],*(round(z[k],5) for k in ['noise','bias','rgb']))
