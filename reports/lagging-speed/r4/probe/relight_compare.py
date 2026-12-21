"""Separate edit checks. No Cycles, no speed comparisons across scenes."""
from pathlib import Path
from tables import D,R,save,digest,pair
import json,sys,re,csv
import numpy as np
def read(p):return json.loads(p.read_text())
def collect(code):
    at=D/'lights'/code
    files=sorted(at.glob('*/'+('stats.json' if code=='c' else 'edit.json')),key=lambda x:int(x.parent.name[1:]))
    assert len(files)==8 and ''.join(p.parent.name[0] for p in files)=='ABABBABA'
    sides=[[],[]]
    results=[]
    h,w=(1080,1920) if code=='c' else (720,1280)
    for p in files:
        row=read(p)
        path=p.parent
        log=(path/'log').read_text()
        req=read(path/'request.json')
        side=int(path.name[0]=='B')
        assert req['flags']['NB_STILL_EXACT_GUIDES']==side
        assert all(req['flags'][k]==v for k,v in [('NB_OIDN_DEVICE','metal'),('NB_OIDN_PREFILTER','accurate'),('NB_DENOISER','quality')])
        assert req['sha']==digest(Path(req['args'][0]))
        assert log.count('oidn[metal]: execute ')==3 and 'fallback' not in log
        assert row['raw']['seeds']==[17431]*3
        markers=re.findall(r'oidn\[metal\]: exact guide reuse=(true|false)',log)
        if side:assert len(markers)==3 and markers[0]=='false'
        else:assert not markers
        states=['hit' if x=='true' else 'miss' for x in markers] or ['off']*3
        if code=='c':
            assert req['flags']['LAB_EDIT_LIGHTS']==1
            info=re.findall(r'LAB light factor=([.0-9]+) mean=([.0-9]+)',log)
            assert [float(p[0])for p in info]==[.5,2,1]
        else:
            assert row['source']==digest(Path(req['args'][2]))
            info=[json.loads(s[9:]) for s in log.splitlines() if s.startswith('LAB edit ')]
            assert [r['gain']for r in info]==[.5,2,1]
        frames=[]
        for i,gain in enumerate([.5,2,1]):
            v=path/f'gain-{i}.bin'
            rgb=np.fromfile(v,dtype='<f4').reshape(h,w,3)
            mean=float(rgb.mean(dtype=float))
            assert np.isfinite(rgb).all()
            if code=='c':assert abs(float(info[i][1])-mean)<1e-8
            frames.append(dict(ticket=row['ticket'],code=code,run=path.name,arm=path.name[0],binary_sha=req['sha'],i=i,seed=17431,energy=gain,
                               ms=row['raw']['ms'][i],trace=row['raw']['trace_ms'][i],denoise=row['raw']['denoise_ms'][i],
                               status=states[i],mean_rgb=mean,linear_sha=digest(v)))
        assert len({f['linear_sha']for f in frames})==3
        assert frames[0]['mean_rgb']<frames[2]['mean_rgb']<frames[1]['mean_rgb']
        assert frames[-1]['linear_sha']==row['output']==digest(next(path.glob('*.f32')))
        sides[side].append((row,frames))
    assert len({r['ticket'] for side in sides for r,f in side})==1
    assert len({f[0]['binary_sha'] for side in sides for r,f in side})==1
    ticket=sides[0][0][0]['ticket']
    proof,=[r for r in csv.DictReader((R/'leases.csv').open()) if r['ticket']==ticket]
    assert proof['outcome']=='accepted' and proof['scored']=='False'
    assert all(json.loads(proof['other_'+k])==[] for k in ('start','during','end'))
    for (left,ff),(right,gg) in zip(*sides):
        for a,b in zip(ff,gg):
            assert (a['i'],a['energy'])==(b['i'],b['energy'])
            readout=lambda f:np.fromfile(at/f['run']/f"gain-{f['i']}.bin",dtype='<f4')
            delta=(readout(a)-readout(b)).astype(float)
            for t in (a,b):
                t.update(equal=a['linear_sha']==b['linear_sha'],pair_rmse=float(np.mean(delta**2)**.5),
                         changed_pixels=int(np.any(delta.reshape(-1,3)!=0,axis=1).sum()))
                results.append(t)
    a,b=[[x for x,f in s]for s in sides]
    key=dict(scene=code,ticket=ticket,count=len(a),hit=sum(t['status']=='hit' for t in results),miss=sum(t['status']=='miss' for t in results),
        same=sum(t['equal']for t in results)//2,max_rmse=max(t['pair_rmse']for t in results))
    for col in ('warm_ms','trace_ms','denoise_ms'):key.update(pair(a,b,col))
    print(code,*(k+'='+str(round(key[k],7)) for k in ('hit','miss','same','max_rmse','warm_ms_A','warm_ms_B','warm_ms_median_pct','warm_ms_forward_pct','warm_ms_reverse_pct','denoise_ms_median_pct')))
    return key,results
if __name__=='__main__':
    totals=[];reads=[]
    for code in sys.argv[1:]:
        summary,obs=collect(code);totals.append(summary);reads.extend(obs)
    save('lights',totals);save('light-frames',reads)
