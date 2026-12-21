"""Offline recheck in the working evidence directory. No images, GPU or float buffer inputs required."""
from pathlib import Path
import csv,json,hashlib,statistics,math,sys,shutil,re
r=Path(__file__).resolve().parent
e=r/'evidence'
from panels20 import verify as verify_panel,active
from dispatch20 import audit_dispatch
m=statistics.median
def read(path):return json.loads(path.read_bytes())
def check(z):
    assert all(math.isfinite(z[k]) for k in ('bias_pct','worst_pct','noise_pct'))
    assert z['noise_pct']>=0 and abs(z['worst_pct']-max(map(abs,z['rgb_pct'])))<1e-5
    return abs(z['bias_pct'])<=2 and z['worst_pct']<=3
def passes(n,c):return check(n) and check(c) and n['noise_pct']<=c['noise_pct']
def csvfile(fn,rows):
    if rows:
        with (r/fn).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
assert __debug__
stages={z['name']:z['tree'] for z in csv.DictReader((r/'stages.csv').open())}
main=stages['candidate']
tickets={}
for ln in (r/'queue.log').read_text().splitlines():
    ts,what,key,*meta=ln.split()
    d=tickets.setdefault(key,{})
    assert what not in d
    d[what]=(int(ts),meta)
ledger={}
for key,z in tickets.items():
    if 'RETURN' not in z:
        assert 'live' in sys.argv and key==list(tickets)[-1];continue
    rc=int(z['RETURN'][1][0])
    t=z['TAKE'][0];end=z['END'][0];own=z['TAKE'][1][0]
    assert 0<=end-t<=570 and own==z['END'][1][0]
    base=e/key
    b=n=0
    if (base/'manifest.json').is_file():
        a=read(base/'manifest.json')
        assert a['owner']==own and a['label']==key and bool(a['rc'])==bool(rc)
        for file,size,h in a['files']:
            f=base/file
            assert base in f.resolve().parents and f.stat().st_size==size,(key,file)
            assert hashlib.sha256(f.read_bytes()).hexdigest()==h,(key,file)
        for name in ('buffers.csv','released.csv'):
            if (base/name).exists():
                for fname,nb,h in csv.reader((base/name).open()):
                    assert re.fullmatch('[a-f0-9]{64}',h) and int(nb)>0
                    n+=1;b+=int(nb)
    else:assert rc!=0,key
    idle=read(base/'idle.json') if (base/'idle.json').exists() else {}
    pre=read(r/f'before-{key}.json')
    if rc==0:
        assert idle['ok'] and m(idle['device'])<=12 and max(idle['device'])<25 and idle['window_median']<=60
        assert pre['gpu']['Device']<16 or pre.get('queued')
    ledger[key]=dict(pre=pre['gpu']['Device'],gpu_median=idle.get('median'),ws_cpu=idle.get('window_median'),label=key,ticket=own,request=z['REQUEST'][0],start=t,end=end,wait_s=t-z['REQUEST'][0],held_s=end-t,rc=rc,buffers=n,released_bytes=b)
csvfile('incidents.csv',list(ledger.values()))
print('receipts',len(ledger),*[sum(a[x] for a in ledger.values()) for x in ('wait_s','held_s','buffers','released_bytes')],max(a['held_s'] for a in ledger.values()))
assert not any(f for f in r.rglob('*') if f.suffix in ('.raw','.f32','.oidn','.albedo','.npy','.film','.rgb','.exr','.rgba','.normal','.npz'))
def owner(k):
    assert ledger[k]['rc']==0
    return ledger[k]['ticket']
def valid(k):return k in ledger and not ledger[k]['rc']
def printrow(key,label,tree,ms,cs,pairs,complete=True,reason=''):
    ok=all(passes(n,c) for n,c in pairs)
    assert ms>0 and cs>0
    local=''
    if key in active:
        verify_panel(label)
        g=read(r/f'detail-{label}.json')
        assert g['owner']==owner(label) and g['tree']==tree
        local=g['gate']
        if not local:reason='Display detail did not match Cycles'
    qual=ok and complete and local is not False
    row=dict(scene=key,label=label,ticket=owner(label),tree=tree,neo_ms=ms,cycles_ms=cs,difference_ms=ms-cs,
        n=len(pairs),noise_neo=max(n['noise_pct'] for n,c in pairs),noise_cycles=max(c['noise_pct'] for n,c in pairs),
        abs_neo=max(abs(n['bias_pct']) for n,c in pairs),abs_cycles=max(abs(c['bias_pct']) for n,c in pairs),
        rgb_neo=max(n['worst_pct'] for n,c in pairs),rgb_cycles=max(c['worst_pct'] for n,c in pairs),
        linear_ok=ok,detail_ok=local,complete=complete,speedup=cs/ms if qual and tree==main else '',remark=reason)
    return row
rows=[]; detail=[];costs=[]
def add(key,label,pairs,stage='candidate',complete=True,reason='',suffix=''):
    for x in pairs:
        n,c=x['neo'],x['cycles']
        assert x['owner']==owner(label) and x['tree']==stages[stage] and x['quality']==passes(n,c)
        assert all(len(x[k])==3 and min(x[k])>0 for k in ('ms','cy_ms'))
        assert x['warm']==m(x['ms'][1:]) and x['cy_warm']==m(x['cy_ms'][1:])
        p=read(e/label/f"post{x['order']}{suffix}/result.json")['result']
        traces=p['layer_traces'] if 'layer_traces' in p else {'main':p['trace']}
        assert all(a['metal_rt'] and a['spp'] in x['budgets'].values() for a in traces.values())
        assert [a['ms'] for a in p['rows']]==x['ms'] and p['rows'][-1]['sha']==x['neo_raw']
        cy=read(e/label/f"cycles{x['order']}/result.json")['result']
        assert cy['rows'][0]['ms']==x['cy_ms'] and cy['rows'][0]['rgb_sha256']==x['cy_raw']
        for name,t in traces.items():
            audit_dispatch(t)

            detail.append(dict(scene=key,stage=stage,owner=x['owner'],seed=x['seed'],reference=x['reference'],layer=name,spp=t['spp'],sample_group=t['sample_group'],bands=t['wave_bands'],longest_ms=max(t['submission_ms']),median_trace_ms=m(t['trace_ms'][1:]) if type(t['trace_ms'])==list else t['trace_ms'],flat=t.get('flat_analytic_mass'),ms=x['warm'],cy_ms=x['cy_warm'],noise=n['noise_pct'],cy_noise=c['noise_pct'],bias=n['bias_pct'],worst=n['worst_pct'],cy_bias=c['bias_pct'],cy_worst=c['worst_pct'],passed=x['quality']))
    assert [x['seed'] for x in pairs]==([17431,7927] if complete else [17431])
    assert len({x['reference'] for x in pairs})==1
    med=lambda k:m(t for x in pairs for t in x[k][1:])
    z=printrow(key,label,stages[stage],med('ms'),med('cy_ms'),[(x['neo'],x['cycles']) for x in pairs],complete,reason)
    return z

def product(key,label,folder,types,cap,ready=True):
    c=read(folder/'cycles/record.json')
    assert c['clean'] and c['owner']==owner(label) and c['tag']=='cycles'
    for tag in types:
        stage='candidate' if tag in ('sparse','s125','s150','s175') else tag
        batch=[]
        for seed in (365,2027,7919):
            base=folder/f'{tag}-{cap}-{seed}'
            t=read(base/'record.json')
            assert t['clean'] and t['owner']==owner(label) and t['head']==stages[stage]
            assert (t['scene'],t['reference'],t['seed'],t['cap'])==(c['scene'],c['reference'],seed,cap)
            ok=passes(t['linear'],c['linear'])
            assert ok==read(base/'check.json')['pass_noise_bias']
            q=read(base/'request.json')
            assert q['program']==read(r/f'builds/{stage}.json')['sha256']['gpu_bench']
            assert q['flags']['NB_STILL_EXACT_GUIDES']==q['flags']['HB_STILL_EXACT_GUIDES']=='0'
            assert (q['flags'].get('NB_STILL_SPARSE')==1)==(tag=='sparse')
            assert t['row']['avg_spp'] is not None and t['row']['avg_spp']<=cap

            a=t['row']
            costs.append(dict(raw=t['raw'],scene=key,label=label,tag=tag,tree=t['head'],owner=t['owner'],seed=seed,actual=a['avg_spp'],trace_ms=a['trace_ms'],denoise_ms=a['denoise_ms'],total_ms=a['warm_ms'],cy_ms=c['row']['warm_ms'],noise=t['linear']['noise_pct'],cy_noise=c['linear']['noise_pct'],bias=t['linear']['bias_pct'],worst=t['linear']['worst_pct'],pass_linear=ok))
            batch.append(t)
        if tag=='candidate' and label.endswith('Pair'):
            rows.append(printrow(key,label,main,m(x['row']['warm_ms'] for x in batch),c['row']['warm_ms'],[(x['linear'],c['linear']) for x in batch],ready,'review' if not ready else ''))
for key,label,cap in [('phone','phonePair',144),('speaker','speakerPair',80)]:
    if valid(label):
        product(key,label,e/label,'aux prior oldExact sp5eb536 spab9971 sp16a645 sp959076 candidate sparse'.split(),cap)
    reverse=label.replace('Pair','Reverse')
    if valid(reverse):product(key,reverse,e/reverse,['aux','sparse','candidate'],cap,False)
    sweep=label.replace('Pair','Sweep')
    if valid(sweep):product(key,sweep,e/sweep,['aux','candidate','s125','s150','s175'],cap,False)
    for block,order in read(r/'product-order.json').items():
        exp=key+block
        if valid(exp):product(key,exp,e/exp,order,cap,False)
csvfile('products-cost.csv',costs)

other=[]
if valid('volumeC'):
    split=read(e/'volumeC/volume/candidate/quality.json')
    assert split['owner']==owner('volumeC') and split['head']==main and split['clean']
    other.append(printrow('volume','volumeC',main,split['ms'],split['cy_ms'],[(split['neo'],split['cycles'])],False,'4x256 diagnostic only; split and single disagree'))
    if valid('volumeOnce'):
        u=read(e/'volumeOnce/volume/candidate/quality.json')
        assert u['owner']==owner('volumeOnce') and u['head']==main and u['clean']
        assert all(split[k]==u[k] for k in ('reference','seed','head','adaptive','cap'))
        v,=read(e/'volumeOnce/volume/cycles/rows.json')
        assert v['spp']==1024 and v['renders']==1 and v['ms']==u['cy_ms']
        ok=passes(split['neo'],split['cycles'])==passes(u['neo'],u['cycles'])
        rows.append(printrow('volume','volumeOnce',main,u['ms'],u['cy_ms'],[(u['neo'],u['cycles'])],ok,'Single Cycles call disagrees with four subsets' if not ok else ''))
if valid('waterShort'):
    z=read(e/'waterShort/water/candidate/quality.json')
    assert z['owner']==owner('waterShort') and z['head']==main and z['clean']
    assert [x['seed'] for x in z['rows']]==[171,353,7919]
    rows.append(printrow('water','waterShort',main,m(x['ms'] for x in z['rows']),z['cy_ms'],[(x['linear'],z['cycles']) for x in z['rows']]))
for k,label in [('classroom','classC'),('monster','monsterC'),('junk','junkC'),('lone-monk','loneC'),('barcelona-pavilion','barcaC'),('racing-car','raceC'),('spring','springSafe'),('scanlands','scanSafe')]:
    if not valid(label):continue
    stage=read(e/label/'input.json')['stage']
    pairs=[read(e/label/f'quality-{i}.json') for i in (1,2)]
    for i,x in enumerate(pairs,1):
        ref=read(e/label/f'reference-{i}.json')
        assert x['reference']==ref['target'] and ref['seed']==[233,9941]
        assert x['source']['sha256']==ref['source']
        if k=='racing-car':assert sorted(x['budgets'].values())==[12,70]
    row=add(k,label,pairs,stage)
    if stage!='candidate':
        row.update(complete=False,speedup='',remark='Isolated instrumentation tree. '+row['remark'])
        other.append(row)
    else:rows.append(row)
    if k in ('classroom','monster'):
        more=[read(e/label/f'quality-{i}-density.json') for i in (1,2)]
        for a,b in zip(pairs,more):
            assert a['cy_raw']==b['cy_raw'] and a['reference']==b['reference'] and a['cy_ms']==b['cy_ms']
        row=add(k,label,more,'density',reason='diagnostic lamp density',suffix='-density')
        other.append(row)
csvfile('instance-cost.csv',detail)
csvfile('paired.csv',rows)
csvfile('diagnostics.csv',other)
for a in rows+other:
    print(a['label'],round(a['cycles_ms'],2),round(a['neo_ms'],2),round(a['noise_neo'],3),round(a['noise_cycles'],3),round(a['abs_neo'],3),round(a['rgb_neo'],3),round(a['speedup'],3) if a['speedup'] else '-')
