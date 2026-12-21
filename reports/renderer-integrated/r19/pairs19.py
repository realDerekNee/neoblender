"""Summarise each diagnostic against its own ticket, never copy a speed to the main benchmark."""
import csv,hashlib,json,statistics
from pathlib import Path
r=Path(__file__).resolve().parent
m=statistics.median
def load(f):return json.loads(f.read_text())
st={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
out=[]
for d in sorted((r/'evidence').glob('*')):
    if not (d/'manifest.json').exists():continue
    manifest=load(d/'manifest.json')
    if manifest['task']!='compare19' or manifest['rc']:continue
    records=[load(p) for p in sorted(d.glob('quality-*-*.json'))]
    assert len(records)==4 and len({x['reference'] for x in records})==1 and len({x['scene'] for x in records})==1
    assert {x['owner'] for x in records}=={manifest['owner']} and len({x['stage'] for x in records})==2
    for seed in (17431,7927):
        sub=[x for x in records if x['seed']==seed]
        assert len(sub)==2 and sub[0]['cy_raw']==sub[1]['cy_raw'] and sub[0]['cy_ms']==sub[1]['cy_ms']
        assert sub[0]['budgets']==sub[1]['budgets']
        if any(a['stage']=='guideFast' for a in sub):assert sub[0]['binary']==sub[1]['binary']
    for tag in sorted({x['stage'] for x in records}):
        rows=[a for a in records if a['stage']==tag]
        assert all(x['tree']==st[tag] for x in rows)
        traces=[]
        for t in rows:
            folder=d/f"post{t['order']}{tag}"
            tr=load(folder/'result.json')['result']['trace']
            assert tr['spp']==12 and tr['metal_rt'] and not tr.get('adaptive')
            traces.append(tr)
        key=lambda f:m(z for t in traces for z in t[f][1:])
        signed=lambda f:max(abs(t['neo'][f]) for t in rows)
        times=m(z for t in rows for z in t['ms'][1:])
        out.append(dict(scene=rows[0]['scene'],label=d.name,owner=manifest['owner'],stage=tag,
             tree=st[tag],ms=times,trace=key('trace_ms'),denoise=key('denoise_ms'),cy_ms=m(z for t in rows for z in t['cy_ms'][1:]),
             noise=signed('noise_pct'),bias=signed('bias_pct'),rgb=signed('worst_pct'),passes=all(a['quality'] for a in rows)))
        v=out[-1]
        print(v['scene'],tag,*(round(v[k],3) for k in ['ms','trace','denoise','cy_ms','noise','bias','rgb']),v['passes'])
if out:
    with (r/'supplement.csv').open('w') as fp:
        a=csv.DictWriter(fp,fieldnames=list(out[0]),lineterminator='\n')
        a.writeheader()
        a.writerows(out)
