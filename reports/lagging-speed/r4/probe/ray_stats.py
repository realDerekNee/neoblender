"""Compare encoder timestamps per active ray. These frames never enter an engine score."""
from pathlib import Path
import sys,statistics as st,json,re,csv,hashlib
from collections import defaultdict
parts=('queues','intersect','shade','shadow','resolve','adaptive','dilate')
def digest(b):
    return hashlib.sha256(b).hexdigest()

def export(src,out):
    import numpy as np
    rows=[]
    for i,p in enumerate(sorted((src/'rays/s').glob('*-meter*-*'))):
        label,binary,arm,seed=p.name.split('-')
        assert i==int(label)
        log=(p/'log').read_text()
        r=json.loads((p/'stats.json').read_text())
        q=json.loads((p/'request.json').read_text())
        assert q['sha']==digest((src/binary/'gpu_bench').read_bytes())
        assert q['flags']['NB_STILL_EXACT_GUIDES']==0 and q['flags']['NB_ADAPTIVE']==.03
        assert not q['flags'].get('NB_STILL_PRECISION') and r['spp']==80
        assert log.count('nb: packed directional lobe limit=3')==(3 if arm=='B' else 0)
        assert 'reuse=true' not in log and log.count('oidn[metal]: execute')==3
        assert all(int(x)==0 for limits in re.findall(r'nb: ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)',log) for x in limits)
        data=log.split('LAB end ')
        assert len(data)==4
        rays=re.findall(r'LAB rays main=(\d+) shadow=(\d+)',log)
        assert len(rays)==3 and len(set(rays))==1
        masks=np.fromfile(p/'a.bin',dtype='<f4').reshape(720,1280,4)[:,:,3]
        assert np.isin(masks,[16,32,48,64,80]).all()
        samples=int(masks.sum(dtype=np.float64))
        assert abs(samples-r['avg_spp']*masks.size)<.1
        assert all(int((masks>n).sum())==count for n,count,_ in r['active'])
        file,=p.glob('*.f32')
        assert digest(file.read_bytes())==r['output']
        for j,(main,shadow) in enumerate(rays):
            events={k:(int(ns),int(n),int(bad)) for k,ns,n,bad in re.findall(r'LAB counter timestamp (\w+) (\d+) (\d+) (\d+)',data[j])}
            assert set(events)==set(parts) and all(bad==0 for ns,n,bad in events.values())
            total=int(data[j+1].splitlines()[0])
            assert total==sum(n for ns,n,bad in events.values())==828
            rows.append(dict(ticket=r['ticket'],step=i,arm=arm,seed=seed,frame=j,samples=samples,
                 primary_and_bounce=main,shadow_rays=shadow,encoders=total,counts_sha=digest(masks.tobytes()),
                 final_film_sha=r['output'],binary_sha=q['sha'],**{k+'_ns':events[k][0] for k in parts}))
    with (out/'ray-cost.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def verify(out):
    with (out/'ray-cost.csv').open()as f:data=list(csv.DictReader(f))
    assert len(data)==36 and len({r['binary_sha'] for r in data})==1
    assert len({r['ticket'] for r in data})==1
    with (out/'sources.csv').open()as f:source,=[r for r in csv.DictReader(f) if r['program']=='meterk']
    assert all(r['binary_sha']==source['gpu_bench'] for r in data)
    with (out/'leases.csv').open()as f:lease,=[r for r in csv.DictReader(f) if r['ticket']==data[0]['ticket']]
    assert lease['outcome']=='accepted' and lease['scored']=='False'
    with (out/'frames.csv').open()as f:
        clean=[r for r in csv.DictReader(f) if r['batch']=='kernel4' and r['arm'] in ('A','C')]
    assert len(clean)==12 and all(r['ticket']!=data[0]['ticket']for r in clean)
    for r in data:
        if int(r['frame'])!=2:continue
        arm={'A':'A','B':'C'}[r['arm']]
        matched=[f for f in clean if f['seed']==r['seed'] and f['arm']==arm]
        assert len(matched)==2 and all(f['linear_sha']==r['final_film_sha'] for f in matched)
        assert all(abs(float(f['avg_spp'])*1280*720-int(r['samples']))<.01 for f in matched)
    frames=defaultdict(dict)
    for i,r in enumerate(data):
        assert int(r['step'])==i//3 and int(r['frame'])==i%3
        assert r['arm']==('AB'*3+'BA'*3)[i//3] and int(r['encoders'])==828
        assert all(int(r[k+'_ns'])>0 for k in parts)
        assert int(r['samples'])<=int(r['primary_and_bounce'])<=int(r['samples'])*10
        assert 0<int(r['shadow_rays'])<=int(r['primary_and_bounce'])
        frames[i//6,i%3][r['arm']]=r
    diffs=[]
    for (group,j),pair in frames.items():
        a,b=pair['A'],pair['B']
        assert a['seed']==b['seed']
        if j==2:
            diffs.append([a['seed'],int(b['samples'])-int(a['samples']),a['counts_sha']==b['counts_sha'],
                int(b['primary_and_bounce'])-int(a['primary_and_bounce']),int(b['shadow_rays'])-int(a['shadow_rays'])])
    assert diffs and all(d[1:]==[0,True,0,0] for d in diffs)
    print(data[0]['ticket'],len(data)*828,'encoders. Final-frame seed, sample delta, identical counts, main delta, shadow delta',diffs)
    hot=[r for r in data if int(r['frame'])>0]
    for arm in 'AB':
        print(arm,{k:st.median(int(r[k]) for r in hot if r['arm']==arm) for k in ('samples','primary_and_bounce','shadow_rays')})
    for part in parts:
        ray='shadow_rays' if part=='shadow' else 'primary_and_bounce' if part in ('shade','intersect') else 'samples'
        delay=lambda r:int(r[part+'_ns'])/int(r[ray])
        medians=[(st.median(int(r[part+'_ns'])*1.e-6 for r in hot if r['arm']==a),st.median(delay(r)for r in hot if r['arm']==a))for a in 'AB']
        delta=100*(st.median(delay(p['B'])/delay(p['A'])for (group,j),p in frames.items() if j)-1)
        print(part,*[f'{ms:.3f} ms {cost:.5f} ns' for ms,cost in medians],f'{delta:+.2f}%')

if __name__=='__main__':
    root=Path(sys.argv[1])
    if len(sys.argv)>2:export(Path(sys.argv[2]),root)
    verify(root)
