"""Summarize certified same-setting frames and independent reference identities; never assign any scores."""
from pathlib import Path
from statistics import median
import sys,json,hashlib,csv,math
sys.path.insert(0,'.integrate/rc15')
import regression15 as reg
B=Path(__file__).resolve().parent
A=B.parents[1]/'final'
assert A.resolve()==reg.OLD.resolve() and B.resolve()==reg.NEW.resolve()
def read(p):return json.loads(p.read_text())
def emit(filename,rows):
    with (B/filename).open('w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def median_or_blank(rows,key):
    values=[r[key] for r in rows]
    if not all(values):
        assert not any(values)
        return ''
    return median(map(float,values))
def main():
    reg.d.f.release()
    assert read(A/'registry.json')['head']==reg.FIRST_SHA
    assert read(B/'registry.json')['head']==reg.d.f.FROZEN
    assert read(A/'registry.json')['machine']==read(B/'registry.json')['machine']
    assert read(A/'registry.json')['blender']==read(B/'registry.json')['blender']
    old,new=(read(x/'verified.json') for x in [A,B])
    paired=[];cost=[];warm=[]
    for k,r in new.items():
        assert r['head']==reg.d.f.FROZEN and r['evidence']==k+'-trials.csv'
        rows=reg.get_records(B,k)
        assert rows and all(row['noise_ok']=='True' and row['energy_ok']=='True' for row in rows)
        assert math.isclose(median(float(x['ms']) for x in rows),r['neo_ms'])
        cy=r['cycles_ms'];neo=r['neo_ms'];trace=median_or_blank(rows,'trace')
        cost.append(dict(scene=k,recipe=r['tag'],cap=r['cap'],avg_spp_min=min((float(x['avg_spp']) for x in rows if x['avg_spp']),default=''),
            avg_spp_max=max((float(x['avg_spp']) for x in rows if x['avg_spp']),default=''),cycles_ms=cy,neo_ms=neo,goal_ms=cy/10,
            excess_ms=neo-cy/10,trace_ms=trace,trace_pct=100*trace/neo,denoise_ms=median_or_blank(rows,'denoise'),head=r['head']))
        if k not in old:continue
        assert old[k]['head']==reg.FIRST_SHA
        def trials(base):
            records=reg.csvrows(base/(k+'-trials.csv'))
            assert all(rr['clean']=='True' and rr['head']==read(base/'registry.json')['head'] for rr in records)
            assert len(set(row['ref'] for row in records))==1
            return {(row['tag'],row['cap'],row['seed']):row for row in records if row['tag']!='cycles'}
        x,y=trials(A),trials(B)
        assert x.keys()==y.keys()
        for slot,a in x.items():
            b=y[slot]
            assert all(len(c['raw'])==64 and len(c['ref'])==64 for c in [a,b])
            eligible=all((z['tag'],str(z['cap']))==slot[:2] and int(slot[2]) in z['seeds'] for z in (old[k],r))
            paired.append(dict(scene=k,recipe=slot[0],cap=slot[1],seed=slot[2],selected=eligible,raw_equal=a['raw']==b['raw'],
                reference_equal=a['ref']==b['ref'],raw1=a['raw'],raw2=b['raw'],reference1=a['ref'],reference2=b['ref'],
                noise1=a['noise_pct'],noise2=b['noise_pct'],bias1=a['bias_pct'],bias2=b['bias_pct'],worst1=a['worst_pct'],worst2=b['worst_pct']))
            if not eligible:continue
            series=[reg.observed(base,k,item) for base,item in [(A,a),(B,b)]]
            for n,times in enumerate(series):
                assert min(times)>0 and len(times)>=2
                assert math.isclose(median(times),float((a,b)[n]['ms']),abs_tol=1e-6)
                warm.append(dict(scene=k,recipe=slot[0],cap=slot[1],seed=slot[2],freeze=n+1,hot_ms=json.dumps(times),
                                 median_ms=median(times),span_ms=max(times)-min(times),head=(old[k],r)[n]['head']))
    cost.sort(key=lambda row:-row['excess_ms'])
    emit('cost.csv',cost);emit('pixels.csv',paired);emit('hot.csv',warm)
    print('selected',len(cost),'paired rows',len(paired),'seed times',len(warm))
    for c in cost:print(c['scene'],*(round(c[x],3) for x in ('goal_ms','excess_ms','trace_pct')))
if __name__=='__main__':main()
