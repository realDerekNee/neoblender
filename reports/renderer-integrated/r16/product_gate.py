"""Screen all snapshots, and keep noisy or incomplete rows in the table."""
from pathlib import Path
import csv,statistics,json,sys
r=Path(__file__).resolve().parent
S=list(csv.DictReader((r/'stages.csv').open()))
queue=(r/'queue.log').read_text().splitlines()
def read(f):return json.loads(f.read_text())
def gate(label):
    base=r/label
    if not (base/'cycles/record.json').exists():return
    c=read(base/'cycles/record.json')
    owner=c['owner']
    assert any(' TAKE '+label+' '+owner in t for t in queue)
    if not any(' RETURN '+label+' 0' in t for t in queue):return
    rows={}
    for s in S:
        stage=s['name']
        files=[f for f in base.glob(stage+'-*/record.json') if f.parent.name.rsplit('-',2)[0]==stage]
        data=sorted([read(f) for f in files],key=lambda a:a['seed'])
        if not data:continue
        assert [x['seed'] for x in data]==[365,2027,7919]
        for x in data:
            assert x['head']==s['tree'] and x['owner']==owner and x['clean'] and x['reference']==c['reference']
            assert x['row']['denoiser']=='oidn-quality-metal' and x['row']['device']=='metal'
        def spread(v):return max(v)-min(v)
        noise=[x['linear']['noise_pct'] for x in data]
        bias=[abs(x['linear']['bias_pct']) for x in data]
        worst=[x['linear']['worst_pct'] for x in data]
        t=[x['row']['warm_ms'] for x in data]
        hot=[y for x in data for y in x['row']['steps']['ms']]
        cn=c['linear']['noise_pct']
        n=sum(i<=cn for i in noise)
        ok=n==3 and max(bias+[abs(c['linear']['bias_pct'])])<=2 and max(worst+[c['linear']['worst_pct']])<=3
        rows[stage]=dict(stage=stage,ms=statistics.median(t),hot_span=spread(hot),spp=statistics.median(x['row']['avg_spp'] for x in data),n=n,noise=max(noise),bias=max(bias),channel=max(worst),noise_span=spread(noise),bias_span=spread(bias),channel_span=spread(worst),cy_ms=c['row']['warm_ms'],cy_noise=cn,quality=int(ok),slower='',worse='',parent='')
    for i,s in enumerate(S):
        name=s['name']
        if name=='base' or name not in rows:continue
        a=rows[name]
        before='normal' if name=='textures' else S[i-1]['name']
        if before not in rows:continue
        prev=rows[before]
        a['parent']=before
        a['slower']=int(a['ms']-prev['ms']>max(a['hot_span'],prev['hot_span']))
        a['worse']=int(not a['quality'] or any(a[k]-prev[k]>max(a[k+'_span'],prev[k+'_span']) for k in ('noise','bias','channel')))
    if not rows:return
    with (r/(label+'-gate.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows['base'],lineterminator='\n')
        w.writeheader();w.writerows(rows.values())
    for key in ['base','transmission','glass-test','coverage']:
        a=rows.get(key)
        if a:print(label,key,round(a['ms'],2),round(a['noise'],4),a['n'],a['slower'],a['worse'])
for label in sys.argv[1:]:gate(label)
