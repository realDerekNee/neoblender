"""Read-only check of the compact Git report or the full on-machine evidence directory."""
import json,statistics,csv,sys,hashlib,math,re
from pathlib import Path
r=Path(__file__).resolve().parent
def get(f):return json.loads(f.read_bytes())
def table(f):return list(csv.DictReader((r/f).open()))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def pass_pair(x,y):
    for a in (x,y):
        assert all(math.isfinite(v) for v in (a['noise_pct'],a['bias_pct'],a['worst_pct'],*a['rgb_pct']))
        assert a['noise_pct']>=0 and abs(a['worst_pct']-max(map(abs,a['rgb_pct'])))<1e-5
        if abs(a['bias_pct'])>2 or a['worst_pct']>3:return False
    return x['noise_pct']<=y['noise_pct']
def close(a,b):assert abs(float(a)-float(b))<1e-7,(a,b)
assert __debug__
primary=get(r/'builds/candidate.json')['tree']
assert primary.startswith('a41ffdea') and get(r/'builds/aux.json')['tree'].startswith('22bb78e2')
ledger={a['label']:a for a in table('incidents.csv')}
files=flags=0
for name,z in ledger.items():
    d=r/'evidence'/name
    ts,te=map(int,[z['start'],z['end']])
    assert 0<=te-ts==int(z['held_s'])<=570
    if not (d/'manifest.json').exists():
        assert int(z['rc'])!=0
        continue
    m=get(d/'manifest.json')
    assert int(m['rc'])==int(z['rc']) and z['ticket']==m['owner']
    if not m['rc']:
        idle=get(d/'idle.json')
        assert idle['ok'] and statistics.median(idle['device'])<=12 and max(idle['device'])<25 and idle['window_median']<=60
    for f,n,h in m['files']:
        path=d/f
        if not path.is_file():
            assert not f.endswith('request.json'),(name,f)
            continue
        assert d in path.resolve().parents and path.stat().st_size==n and sha(path)==h,(name,f)
        files+=1
        if f.endswith('request.json') and not (name=='tinyC' and f.endswith('/review/request.json')):
            req=get(path)
            assert all(str(req['flags'].get(k))=='0' for k in ('NB_STILL_EXACT_GUIDES','HB_STILL_EXACT_GUIDES')),(name,f)
            flags+=1
leases=sorted((int(z['start']),int(z['end'])) for z in ledger.values())
assert all(y[0]>=x[1] for x,y in zip(leases,leases[1:]))
assert all(x['ancestor']=='yes' for x in table('ancestry.csv')) and len(table('ancestry.csv'))==39
for q in table('qa.csv'):
    assert ledger[q['label']]['ticket']==q['ticket'] and ledger[q['label']]['rc']=='0'
for e in ('cpuC','metalC'):
    for a in ('physics','product'):
        for b,n in [('common',45),('needle',6)]:
            t=table(f'evidence/{e}/candidate-{a}-{b}.csv')
            assert len(t)==n and all(z['passed']=='True' for z in t)
cases=table('paired.csv')
assert len(set(c['scene'] for c in cases))==len(cases)
passed={}
for row in cases:
    name=row['label'];k=row['scene'];d=r/'evidence'/name
    ticket=row['ticket']
    assert row['tree']==primary and ledger[name]['rc']=='0' and ledger[name]['ticket']==ticket
    assert (d/'manifest.json').is_file()
    med=statistics.median
    good=True
    if k in ('phone','speaker'):
        cap=144 if k=='phone' else 80
        a=get(d/'cycles/record.json')
        assert a['owner']==ticket and a['clean'] and a['row']['device']=='METAL'
        c=a['row']['warm_ms']
        pairs=[];tm=[]
        for seed in [365,2027,7919]:
            for tag in ('aux','candidate'):
                f=d/f'{tag}-{cap}-{seed}'
                b=get(f/'record.json');q=get(f/'request.json')
                h=get(r/f'builds/{tag}.json')
                assert q['program']==h['sha256']['gpu_bench'] and b['head']==h['tree']
                assert b['clean'] and b['owner']==ticket and b['seed']==seed and b['reference']==a['reference']
                assert 0<b['row']['avg_spp']<=cap and b['row']['device']=='metal'
            tm.append(b['row']['warm_ms'])
            pairs.append((b['linear'],a['linear']))
        t=med(tm)
    elif k=='volume':
        x=get(d/'volume/candidate/quality.json')
        assert x['owner']==ticket and x['head']==primary and x['clean']
        t=x['ms'];c=x['cy_ms'];pairs=[(x['neo'],x['cycles'])]
        src=get(d/'volume/cycles/rows.json')
        assert name=='volumeOnce' and len(src)==1 and src[0]['spp']==1024 and src[0]['renders']==1
        assert src[0]['seed']==17431 and not src[0]['adaptive'] and not src[0]['denoise']
        close(c,src[0]['ms'])
        z=get(r/'evidence/volumeC/volume/candidate/quality.json')
        assert z['reference']==x['reference'] and z['head']==x['head']
        assert (pass_pair(z['neo'],z['cycles'])==pass_pair(x['neo'],x['cycles']))==(row['complete']=='True')

    elif k=='water':
        x=get(d/'water/candidate/quality.json')
        assert x['owner']==ticket and x['head']==primary and x['clean']
        assert [v['seed'] for v in x['rows']]==[171,353,7919]
        pairs=[(a['linear'],x['cycles']) for a in x['rows']]
        t=med(a['ms'] for a in x['rows']);c=x['cy_ms']
    else:
        runs=[get(d/f'quality-{i}.json') for i in (1,2)]
        assert [p['seed'] for p in runs]==[17431,7927]
        assert all(p['owner']==ticket and p['tree']==primary and p['reference']==runs[0]['reference'] for p in runs)
        pairs=[(p['neo'],p['cycles']) for p in runs]
        t=med(v for p in runs for v in p['ms'][1:]);c=med(v for p in runs for v in p['cy_ms'][1:])
        if k in ('lone-monk','barcelona-pavilion','racing-car','scanlands'):
            meta=get(r/f'detail-{name}.json')
            assert meta['owner']==ticket and meta['tree']==primary and str(meta['gate'])==row['detail_ok']
            good=bool(meta['gate'])
    close(t,row['neo_ms']);close(c,row['cycles_ms']);close(t-c,row['difference_ms'])
    assert len(pairs)==int(row['n']) and t>0 and c>0
    linear=all(pass_pair(n,cy) for n,cy in pairs)
    assert str(linear)==row['linear_ok']
    if good and linear and row['complete']=='True':
        close(row['speedup'],c/t)
        passed[k]=round(c/t,4)
    else:assert not row['speedup']
assert not any(t['speedup'] for t in table('diagnostics.csv'))
print('leases',len(leases),'files',files,'fresh timing',flags,'qualified',passed)
