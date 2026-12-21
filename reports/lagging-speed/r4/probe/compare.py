import json,sys,statistics as st,math
from pathlib import Path
from metrics import passes
D=Path(__file__).resolve().parent
def read(batch,code,unfinished=False,arms='AB'):
    ds=[]
    for path in (D/batch/code).glob('*/stats.json'):
        if path.parent.name=='capture':continue
        row=json.loads(path.read_text())
        row['name']=path.parent.name
        row['side']=row['name'][0]
        row['step']=int(row['name'][1:3]) if row['side'] in 'ABCDEFGHI' else -1
        ds.append(row)
    keys={r['ticket'] for r in ds}
    assert len(keys)==1
    key=keys.pop()
    rc=[q for line in (D/'receipts.jsonl').read_text().splitlines() if (q:=json.loads(line))['ticket']==key]
    if not unfinished: assert [x['phase'] for x in rc]==['start','end','accept'] and all(x['other']==[] for x in rc)
    rows=sorted([r for r in ds if r['step']>=0],key=lambda r:r['step'])
    sides=sorted({r['side'] for r in rows})
    n=len(sides)
    assert len(rows)%(2*n)==0 and [r['side'] for r in rows]==sides*(len(rows)//(2*n))+sides[::-1]*(len(rows)//(2*n))
    assert all(i==r['step'] for i,r in enumerate(rows))
    assert len({r['ref'] for r in ds})==1
    rows=[r for r in rows if r['side'] in arms]
    pairs=[sorted(rows[i:i+2],key=lambda r:r['side']) for i in range(0,len(rows),2)]
    assert all(x['seed']==y['seed'] for x,y in pairs)
    cy=[r for r in ds if r['step']==-1]
    return key,pairs,cy
def together(batch,code,k='warm_ms',arms='AB'):
    key,pairs,cy=read(batch,code,arms=arms)
    a,b=zip(*pairs)
    ratio=[y[k]/x[k] for x,y in pairs]
    pct=lambda v:round(100*(v-1),2)
    avg=lambda v:math.exp(st.mean(map(math.log,v)))
    med=lambda v:st.median(v)
    ab,ba=ratio[:len(pairs)//2],ratio[len(pairs)//2:]
    print(batch,code,key,k,'medians',*[round(med(r[k] for r in rs),2) for rs in (a,b)],'geo%',pct(avg(ratio)),'AB BA',pct(avg(ab)),pct(avg(ba)),'median%',pct(med(ratio)),'ratios%',list(map(pct,ratio)))
    if k=='warm_ms':
        print('series',*[f"{r['side']}{r[k]:.0f}" for r in sorted(a+b,key=lambda r:r['step'])])
        print('noise',*[round(max(r['noise_pct'] for r in rs),5) for rs in (a,b,cy) if rs], 'same',sum(x['output']==y['output'] for x,y in pairs),'of',len(pairs),'quality',bool(cy) and all(passes(r,cy[0]) for r in a+b),'cy',cy and round(cy[0]['warm_ms'],1))
if __name__=='__main__':
    for x in sys.argv[1:]:
        for k in ('warm_ms','trace_ms','denoise_ms'):together(*x.split('/')[:2],k,arms=(x.split('/')+['AB'])[2])
