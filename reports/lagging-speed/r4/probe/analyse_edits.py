"""Same binary ON/OFF, no Cycles measurement. Validate every saved edit before computing deltas."""
from tables import D,R,save,pair,digest,wall
from compare import read
from pathlib import Path
import json,statistics,re,sys
import numpy as np
def collect(batch,code):
    ticket,pairs,cy=read(batch,code)
    assert not cy
    a,b=zip(*pairs)
    chart=[];byseed={}
    for (x,y) in pairs:
        logs=[]
        binaries=set()
        signatures=[]
        for r in (x,y):
            folder=D/batch/code/r['name']
            q=json.loads((folder/'request.json').read_text())
            assert q['flags']['NB_STILL_EXACT_GUIDES']==int(r['side']=='B') and q['flags']['NB_OIDN_PREFILTER']=='accurate'
            assert q['sha']==digest(Path(q['args'][0])) and Path(q['args'][0]).parent.name=='trialseed'
            binaries.add(q['sha'])
            f=(folder/'log').read_text()
            calls=4 if code=='h' else 3
            output,=[p for p in folder.iterdir() if p.suffix=='.f32']
            assert r['output']==digest(output)
            assert f.count('oidn[metal]: execute ')==calls
            assert 'Metal retry' not in f and 'fallback' not in f
            marks=re.findall('exact guide reuse=(true|false)|seed change, no guide (snapshot)',f)
            if batch=='change':
                assert 'reuse=true' not in f
                if r['side']=='B':
                    assert marks==[('false','')]+[('','snapshot')]*(calls-1)
            else:
                assert q['flags']['LAB_EDIT_LIGHTS']==1
            if r['side']=='A':assert not marks
            if r['side']=='B':assert len(marks)==calls
            state=['hit' if hit=='true' else 'bypass' if skip else 'miss' for hit,skip in marks] or ['off']*calls
            if code=='h':
                seeds=list(map(int,re.findall('LAB frame seed=([0-9]+)',f)))
                assert seeds==[r['seed']+41*i for i in range(3,-1,-1)]
                samples=[[r[k],*r['hot'][kk]] for k,kk in [('first_ms','ms'),('first_trace_ms','trace'),('first_denoise_ms','denoise')]] if 'first_trace_ms' in r else [[r['first_ms'],*r['hot']['ms']],[None,*r['hot']['trace']],[None,*r['hot']['denoise']]]
            else:
                seeds=r['raw']['seeds']
                assert seeds==([17431]*3 if batch=='lights' else [17513,17472,17431])
                samples=[r['raw'][k] for k in ('ms','trace_ms','denoise_ms')]
            new=[]
            for i in range(calls):
                sha=r['output'] if i==calls-1 else ''
                light=mean=''
                if batch=='lights':
                    light=[.5,2,1][i]
                    gain=folder/f'gain-{i}.bin'
                    sha=digest(gain)
                    im=np.fromfile(gain,'<f4').reshape(1080,1920,3)
                    assert np.isfinite(im).all()
                    mean=im.mean(dtype=np.float64)
                    printout=re.findall(r'LAB light factor=([.0-9]+) mean=([.0-9]+)',f)
                    assert float(printout[i][0])==light and abs(float(printout[i][1])-mean)<1.e-8
                    if i==calls-1:assert sha==r['output']
                if sha:new.append(sha)
                chart.append(dict(ticket=ticket,batch=batch,scene=code,arm=r['side'],run=r['name'],binary_sha=q['sha'],i=i,seed=seeds[i],light=light,mean_rgb=mean,status=state[i],ms=samples[0][i],trace_ms=samples[1][i],denoise_ms=samples[2][i],linear_sha=sha))
            if batch=='lights':assert len(set(new))==3
            signatures.append(new)
        assert len(binaries)==1
        if batch=='lights':
            assert signatures[0]==signatures[1],signatures
        def image(sample):
            return np.fromfile(next((D/batch/code/sample['name']).glob('*.f32')),dtype='<f4')
        drift=float(np.sqrt(np.mean((image(x)-image(y)).astype(float)**2)))
        for row in chart[-2*calls:]:
            row.update(pair_equal=signatures[0]==signatures[1],pair_rmse=drift,noise_change_pp=y['noise_pct']-x['noise_pct'])

    record=dict(batch=batch,scene=code,ticket=ticket,count=len(pairs),same=sum(x['output']==y['output']for x,y in pairs))
    record['max_rmse']=max(e['pair_rmse'] for e in chart)
    record['max_abs_noise_change_pp']=max(abs(e['noise_change_pp']) for e in chart)
    for item in ['warm_ms','trace_ms','denoise_ms']:record.update(pair(a,b,item))
    for phase in ['hit','bypass','miss','off']:record[phase]=sum(e['status']==phase for e in chart)
    print(ticket,batch,code,*(k+'='+str(round(record[k],3)) for k in ['warm_ms_A','warm_ms_B','warm_ms_median_pct','warm_ms_forward_pct','warm_ms_reverse_pct','denoise_ms_median_pct','same','hit','bypass','miss']))
    return record,chart
if __name__=='__main__':
    stamps=[];frames=[]
    for pairname in sys.argv[1:]:
        row,chart=collect(*pairname.split('/'))
        stamps.append(row);frames.extend(chart)
    save('editing',stamps);save('editing-frames',frames)
