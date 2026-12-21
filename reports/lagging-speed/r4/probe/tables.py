"""Recompute gates and paired wall-clock ratios from the actual timed linear frames."""
from pathlib import Path
import json,sys,csv,re,hashlib,statistics as st,math,os,itertools
import numpy as np
from metrics import load,score,passes
import compare
from review_aov import stats
D=Path(os.environ.get('R2_DATA',Path(__file__).resolve().parent));compare.D=D
R=Path(os.environ.get('R2_OUT',D/'tables'))
R.mkdir(parents=True,exist_ok=True)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (R/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows(rows)
def wall(r,k):
    if 'hot' in r:return r['hot']['ms']
    if 'raw' in r:return r['raw']['ms'][1:]
    if 'rows' in r:return r['rows'][0]['ms'][1:]
    if 'measured_ms' in r:return r['measured_ms']
    assert k=='w' and r['timer']=='full_subset_wall'
    return r['ms'][1:]
def first_frame(r):
    if 'first_ms' in r:return r['first_ms']
    if 'raw' in r:return r['raw']['ms'][0]
    if 'rows' in r:return r['rows'][0]['ms'][0]
    return r['ms'][0]
def pct(v):return 100*(v-1)
def geo(x):return math.exp(st.mean(map(math.log,x)))
def delta(x,y):return pct(y/x)
def pair(a,b,key):
    ratios=[y[key]/x[key] for x,y in zip(a,b)]
    n=len(ratios)//2
    return {key+'_'+k:v for k,v in zip(['A','B','median_pct','geo_pct','forward_pct','reverse_pct','wins','worst_pct'],[st.median(x[key] for x in a),st.median(y[key] for y in b),pct(st.median(ratios)),pct(geo(ratios)),pct(geo(ratios[:n])),pct(geo(ratios[n:])),sum(r<=1 for r in ratios),pct(max(ratios))])}
def data(batch,k,verify):
    base=D/batch/k
    arms=sorted({q.parent.name[0] for q in base.glob('*/stats.json') if q.parent.name[0].isupper()})
    key,_,cy=compare.read(batch,k)
    cy,=cy
    ref=D/(cy['scene']+'.npy')
    assert digest(ref)==cy['ref']
    gt=load(ref)
    assert (k!='p' or gt.shape==(360,640,3))
    rc=[json.loads(l) for l in (D/'receipts.jsonl').read_text().splitlines() if json.loads(l)['ticket']==key]
    lease=rc[1]['t']-rc[0]['t']
    assert 0<lease<590
    rows=[]
    for f in sorted(base.glob('*/stats.json')):
        p=f.parent
        if p.name=='capture':continue
        q=json.loads((p/'request.json').read_text())
        r=json.loads(f.read_text())
        log=(p/'log').read_text(errors='replace')
        assert not re.search('Metal retry|kIOGPU|GPU Hang|MTLCommandBufferError|CPU fallback|IOGPUCommandBufferCallbackError|MTLDebug.*error',log,re.I)
        assert all(int(x)==0 for counts in re.findall(r'nb: ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)',log) for x in counts)
        assert r['ticket']==key and r['owner']==q['owner']==key.split('-')[0]
        side=p.name[0] if p.name[0].isupper() else 'Cycles'
        w=wall(r,k)
        assert w and min(w)>0 and math.isclose(r['warm_ms'],(max(w) if k=='w' else st.median(w)),abs_tol=.00005)
        out,=[x for x in p.iterdir() if x.suffix in ('.f32','.rgb')]
        if k in ('w','p') and side!='Cycles':assert q['flags'].get('NB_GUIDE_BOUNDED')==1 and 'bounded guides' in log
        assert r['ref']==cy['ref'] and r['scene']==cy['scene']
        result={}
        if verify or k=='p':
            assert digest(out)==r['output']
            assert q['sha']==digest(Path(q['args'][0]))
            x=np.fromfile(out,dtype='<f4').reshape(gt.shape).astype(float)
            d=score(x,gt)
            for m in ('noise_pct','bias_pct','worst_pct'):
                assert abs(d[m]-r[m])<1e-8
            if k=='p':result=stats(x,gt)
            if k=='s':
                square=np.square(x-gt).sum(-1)
                strip=square[65:110,468:824]
                result.update(strip_share=float(strip.sum()/square.sum()),strip_mse=float(strip.mean()/3),outside_mse=float((square.sum()-strip.sum())/(square.size-strip.size)/3))
        binary=Path(q['args'][0])
        row=dict(batch=batch,code=k,ticket=key,wall_ticket_s=lease,run=p.name,arm=side,program=binary.parent.name if side!='Cycles' else 'Blender',binary_sha=q['sha'],seed=r['seed'],cap=r['spp'],avg_spp=r.get('avg_spp'),active=json.dumps(r.get('active',[]),separators=(',',':')),
            guide_hits=log.count('exact guide reuse=true')+log.count('exact aux reuse=true'),guide_misses=log.count('exact guide reuse=false')+log.count('exact aux reuse=false'),sparse='sparse opaque batch' in log or 'compact opaque still' in log,reserve='specular reserve from=' in log,
            detail='variance-aware glass detail' in log or 'experimental variance correction' in log,blended='combining traced and ideal' in log,emitter='tracking camera-visible emitters' in log,lobe=next(iter(re.findall(r'packed directional lobe limit=(\d)',log)),''),compact=('compact ordinary adaptive transmission' in log or 'specular reserve from=' in log or 'compact opaque still with cached adaptive pipelines' in log),
            first_ms=first_frame(r),metal_library_ms=json.dumps(re.findall(r'hb: metal library ([.\d]+) ms',log)),wall_ms=r['warm_ms'],last_wall_ms=w[-1],series=json.dumps(w),trace_ms=r.get('trace_ms'),denoise_ms=r.get('denoise_ms'),noise_pct=r['noise_pct'],bias_pct=r['bias_pct'],worst_pct=r['worst_pct'],passes=passes(r,cy),linear_sha=r['output'],reference_sha=r['ref'],flags=json.dumps({k:v for k,v in q['flags'].items() if k not in {'NB_SCENE_TRANSPORT','NB_DUMP_AOV'}},sort_keys=True,separators=(',',':')),**result)
        if side!='Cycles':
            assert q['flags']['NB_STILL_EXACT_GUIDES']==0 and row['guide_hits']==row['guide_misses']==0
            assert q['flags'].get('NB_OIDN_PREFILTER')=='accurate'
        row['ordered_calls']=log.count('oidn[metal]: queued 3 filters')
        row['oidn_frames']=log.count('oidn[metal]: execute')
        rows.append(row)
    result=[]
    for first,letter in itertools.combinations(arms,2):
        key,pairs,c=compare.read(batch,k,arms=first+letter)
        a,b=zip(*pairs)
        changes={}
        for item in ['warm_ms','trace_ms','denoise_ms']:changes.update(pair(a,b,item))
        bpass=all(passes(y,cy) for y in b)
        result.append(dict(batch=batch,code=k,ticket=key,arms=first+letter,count=len(pairs),**changes,cy_ms=cy['warm_ms'],same=sum(x['output']==y['output'] for x,y in pairs),noisepct_A=max(x['noise_pct'] for x in a),noisepct_B=max(x['noise_pct'] for x in b),noisepct_cy=cy['noise_pct'],noise_delta_pp_max=max(y['noise_pct']-x['noise_pct'] for x,y in pairs),biaspct_B=max(abs(y['bias_pct']) for y in b),worstpct_B=max(y['worst_pct'] for y in b),passes_B=bpass,passes_A=all(passes(x,cy) for x in a)))
    return rows,result
def main(cases):
    full=[];pairs=[]
    for ticket in cases:
        rows,sums=data(*ticket.split('/'),verify=os.environ.get('QUICK')!='1')
        full.extend(rows);pairs.extend(sums)
        for r in sums: print(ticket,r['arms'],*(k+'='+str(round(r[k],4)) for k in ('warm_ms_A','warm_ms_B','warm_ms_median_pct','trace_ms_median_pct','same','noisepct_A','noisepct_B','noisepct_cy','passes_B')),flush=True)
    save('frames',full);save('pairs',pairs)
    return full,pairs
if __name__=='__main__':main(sys.argv[1:])
