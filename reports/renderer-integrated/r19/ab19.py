from pathlib import Path
import json,hashlib,csv,statistics
r=Path(__file__).resolve().parent
d=r/'evidence/springOrder'
def load(f):return json.loads((d/f).read_text())
manifest=load('manifest.json')
assert manifest['rc']==0
expected={a:b for a,n,b in manifest['files']}
out=[]
for i in range(1,9):
    file=f'ablation-{i}.json'
    a=load(file)
    q=load(f'quality-{i}.json')
    p=load('post'+str(i)+'/result.json')['result']
    t=p['trace']
    assert all(hashlib.sha256((d/path).read_bytes()).hexdigest()==expected[path] for path in [file,f'quality-{i}.json','post'+str(i)+'/result.json'])
    assert q['tree']==a['tree'] and q['seed']==17431 and q['owner']==manifest['owner'] and q['neo_raw']==a['sha'][-1]
    assert len(a['trace'])==len(a['total'])==3 and t['stages']==1 and t['spp']==12
    assert q['reference']==load('quality-1.json')['reference']
    assert q['cy_raw']==load('quality-1.json')['cy_raw']
    row=dict(ticket=q['owner'],order=i,tree=q['tree'],stage=a['stage'],guides=a['mode'],export=a['export'],
        ms=a['warm'],trace_ms=a['warm_trace'],resolve_in_trace_ms=statistics.mean(t['resolve_ms'][1:]),
        filter_ms=statistics.mean(t['denoise_ms'][1:]) if t.get('denoise_ms') else 0,submissions=a['submissions'] or '',
        peak=a['peak'] or '',bands=a['bands'] or '',output=q['neo_raw'],passes=q['quality'],
        **{k:q['neo'][k] for k in ['noise_pct','bias_pct','worst_pct']})
    print(i,row['stage'],*[round(row[k],3) for k in ('ms','trace_ms','resolve_in_trace_ms','filter_ms','noise_pct','bias_pct','worst_pct')],row['passes'])
    out.append(row)
assert [a['stage'] for a in out]==['aux','candidate']*2+['older','loose','loose','loose']
assert out[4]['export']==out[5]['export'] and out[4]['guides']==out[5]['guides']=='uniform'
assert out[0]['output']==out[2]['output'] and out[1]['output']==out[3]['output']
with (r/'spring.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(out)
