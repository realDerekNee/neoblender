"""Only OIDN time on an identical terminal buffer, never a wall clock inference."""
from pathlib import Path
import json,csv,statistics as st,math
r=Path(__file__).resolve().parent
e=r/'evidence'
def read(f):return json.loads(f.read_text())
def passes(x,y):return x['noise_pct']<=y['noise_pct'] and all(abs(z['bias_pct'])<=2 and max(map(abs,z['rgb_pct']))<=3 for z in (x,y))
rows=[]
for diag in ('loneTail','junkTail'):
    base=e/diag
    if not (base/'manifest.json').exists():continue
    ticket=read(base/'manifest.json')
    if ticket['rc']:continue
    for n,seed in enumerate((17431,7927),start=1):
        x=read(base/f'quality-{n}.json')
        t=read(base/f'post{n}/result.json')['result']
        req=read(base/f'post{n}/request.json')
        assert req['owner']==ticket['owner']==x['owner'] and x['tree']==read(r/'builds/tailProbe.json')['tree']
        assert req['flags']['NB_COMPARE_FILTERS']==1 and req['flags']['NB_OIDN_QUALITY']=='high'
        assert x['seed']==seed and x['filter_only'] and t['rows'][0]['sha']==t['rows'][1]['sha']==x['standard_raw']
        assert x['neo_raw']==t['rows'][2]['sha']
        assert x['cy_raw']==read(base/f'cycles{n}/result.json')['result']['rows'][0]['rgb_sha256']
        assert x['reference']==read(base/f'reference-{n}.json')['target']
        a=t['trace']['last_filter_probe_ms']
        assert a==x['cold_abba'] and len(a)==5 and all(math.isfinite(m) and m>0 for m in a)
        assert t['trace']['metal_rt'] and t['trace']['spp']==12 and not t['trace']['noisy_guides']
        assert x['standard_ok']==passes(x['standard'],x['cycles']) and x['quality']==passes(x['neo'],x['cycles'])
        for key,pair in [('standard',[a[1],a[4]]),('neo',a[2:4])]:
            t0=x[key]
            assert st.median(pair)==x['noisy_ms' if key=='neo' else 'prefilter_ms']
            rows.append(dict(scene=x['scene'],label=diag,ticket=ticket['owner'],seed=seed,profile='noisy' if key=='neo' else 'prefilter',
                ms=st.median(pair),first=pair[0],second=pair[1],noise=t0['noise_pct'],baseline=x['cycles']['noise_pct'],
                bias=t0['bias_pct'],rgb=t0['worst_pct'],ok=passes(t0,x['cycles'])))
if rows:
    with (r/'oidn.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for x in rows:print(x['scene'],x['seed'],x['profile'],*[round(x[k],3) for k in ['ms','noise','baseline','bias','rgb']],x['ok'])
