"""Read upload windows directly, with identical instrumentation on every arm."""
from tables import D,R,save,compare
import re,json,sys,csv
from statistics import median,geometric_mean
def scan(batch):
    a=sorted((D/batch/'c').glob('[ABC]??/log'),key=lambda t:int(t.parent.name[1:]))
    arms='ABC'*3
    assert ''.join(t.parent.name[0] for t in a)==arms+arms[::-1]
    rows=[]
    ticket,pairs,_=compare.read(batch,'c')
    for f in a:
        log=f.read_text()
        r=json.loads((f.parent/'stats.json').read_text())
        q=json.loads((f.parent/'request.json').read_text())
        side=f.parent.name[0]
        assert r['ticket']==ticket and q['flags']['NB_DEBUG']==1 and q['flags']['NB_STILL_EXACT_GUIDES']==0
        assert bool(q['flags'].get('NB_STILL_SCENE_BLOCKS'))==(side=='C')
        assert log.count('parallel still geometry scan')==(3 if side=='C' else 0)
        uploads=[float(v)for v in re.findall(r'hb: upload\s+([.0-9]+) ms',log)]
        cache=re.findall(r'hb: metal pso\s+(.+?) cache_hit (\w+)\)',log)
        assert len(uploads)==len(cache)==3
        assert [v[1] for v in cache]==['false','true','true']
        assert log.count('oidn[metal]: execute')==3
        for i in range(3):
            rows.append(dict(ticket=ticket,batch=batch,arm=side,run=f.parent.name,i=i,
                seed=r['raw']['seeds'][i],cache_hit=cache[i][1],pipeline=cache[i][0],
                parallel=int(side=='C'),upload_ms=uploads[i],trace_ms=r['raw']['trace_ms'][i],
                denoise_ms=r['raw']['denoise_ms'][i],wall_ms=r['raw']['ms'][i]))
    assert len({r['pipeline']for r in rows})==1
    for side in 'ABC':
        rr=[t for t in rows if t['arm']==side]
        print(batch,side,'upload first/warm and warm trace/denoise',*[round(median(t[key]for t in rr if (t['i']>0)==warm),3)for key,warm in [('upload_ms',False),('upload_ms',True),('trace_ms',True),('denoise_ms',True)]])
    return rows
out=[]
for test in sys.argv[1:]:out.extend(scan(test))
save('classroom-scan',out)
