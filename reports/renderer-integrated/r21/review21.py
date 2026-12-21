"""Verify completed R21 data only. No renderer invocation, no adjacent rounds counted as timings."""
import json,sys,hashlib,statistics,csv,math,datetime,os,subprocess as sp
from pathlib import Path
from zoneinfo import ZoneInfo
from panels21 import verify,table
r=Path(__file__).resolve().parent
w=Path('.integrate/rr21').resolve()
def obj(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return list(csv.DictReader((r/f).open()))
def check(k):assert k
def pretty(n):return str(datetime.datetime.fromtimestamp(n,ZoneInfo('America/Los_Angeles')).time())
assert __debug__
assert sp.check_output(['git','branch','--show-current']).strip()==b'explore/renderer-integrated'
before=(r/'base.txt').read_text().strip()
assert before.startswith('0fef68d8')
for z in read('ancestry.csv'):
    assert z['ancestor']=='yes'
    sp.run(['git','merge-base','--is-ancestor',z['integrated'],'HEAD'],check=True)
assert len(read('ancestry.csv'))==39
st={x['name']:x['tree'] for x in read('stages.csv')}
assert len(st)==16
for name,tree in st.items():
    meta=obj(r/'builds'/(name+'.json'))
    assert tree==meta['tree']
    for file,h in meta['sha256'].items():
        assert sha(w/'bin'/name/file)==h,(name,file)
host=read('host-matrix.csv')
assert len(host)==136 and all(x['ok']=='True' and x['skips']=='0' and x['tree']==st[x['stage']] for x in host)
assert sum(int(x['tests']) for x in host)==701
jobs={}
for ln in (r/'queue.log').read_text().splitlines():
    stamp,action,label,*v=ln.split()
    item=jobs.setdefault(label,{})
    assert action not in item
    item[action]=int(stamp)
    if action=='TAKE':item['owner']=v[0]
    if action=='END':assert item['owner']==v[0]
    if action=='RETURN':item['rc']=int(v[0])
assert list(jobs)==['tileProof','raceSmall','racePass','raceTiny1','barcaC','volumeOnce','fixedBarca','scanSlice','scanCheck','scanObserve']
queue=[];previous=streak=files=ncmd=0
for key,t in jobs.items():
    assert previous<=t['REQUEST']<=t['TAKE']<t['END']<=t['RETURN']
    previous=t['RETURN']
    assert streak<2
    f=r/'evidence'/key
    m=obj(f/'manifest.json')
    assert m['owner']==t['owner'] and m['rc']==t['rc'] and m['label']==key
    assert {str(p.relative_to(f)) for p in f.rglob('*') if p.is_file() and p.name!='manifest.json'}=={q[0] for q in m['files']}
    for path,size,h in m['files']:
        p=f/path;files+=1
        assert f in p.resolve().parents and sha(p)==h and p.stat().st_size==size
        if p.name=='request.json':
            req=obj(p);ncmd+=1
            assert req['exclusive_preflight'] and req['owner']==t['owner']
            assert all(str(req['flags'][pre+'B_STILL_EXACT_GUIDES'])=='0' for pre in 'NH')
    j=obj(r/(key+'-safety.json'))
    assert j['pid']==int(m['owner']) and all(j[k]==t[k] for k in ('TAKE','END','RETURN','rc'))
    d=obj(f/'idle.json')
    a=obj(r/('arrival-'+key+'.json'));b=obj(r/('before-'+key+'.json'))
    assert d['ok'] and len(d['device'])==5 and b['gpu']['Device']==8 and t['END']-t['TAKE']<570
    if j['device']:
        assert t['rc']==76
        assert 'Caused GPU Hang' in (r/(key+'-recovery.log')).read_text()
        streak+=1
    elif not t['rc']:streak=0
    if (f/'continuous.json').exists():assert not obj(f/'continuous.json')['errors']
    queue.append(dict(name=key,pid=m['owner'],start_LA=pretty(t['TAKE']),end_LA=pretty(t['END']),wait=t['TAKE']-t['REQUEST'],
                      hold=t['END']-t['TAKE'],arrival_pct=a['gpu']['Device'],pre_pct=b['gpu']['Device'],
                      device_pct=' '.join(map(str,d['device'])),windowserver=d['window_median'],rc=t['rc'],metal_fault=j['device'],streak=streak))
assert streak==2 and ncmd==25 and sum(x['metal_fault'] for x in queue)==4
table(r/'tickets.csv',queue)
assert not any(z.is_file() and z.suffix in {'.raw','.f32','.albedo','.oidn','.rgb','.npz','.npy','.exr','.normal'} for d in (r,w/'tmp') for z in d.rglob('*'))
times=[]
for lab in ['barcaC','fixedBarca']:
    verify(lab)
    folder=r/'evidence'/lab
    proof=obj(r/f'detail-{lab}.json')
    assert not proof['gate'] and proof['complete'] and proof['gradient_pass']==0
    crops=read(f'detail-{lab}.csv')
    for ix,seed in enumerate((17431,7927),1):
        x=obj(folder/f'quality-{ix}.json')
        cy=obj(folder/f'cycles{ix}/result.json')['result']
        neo=obj(folder/f'post{ix}/result.json')['result']
        ref=obj(folder/f'reference-{ix}.json')
        assert x['owner']==jobs[lab]['owner'] and jobs[lab]['rc']==0 and st['candidate']==x['tree']==proof['tree']
        assert x['binary']==obj(r/'builds/candidate.json')['sha256']['instanced']
        assert x['source']['sha256']==ref['source']==proof['source']
        assert x['reference']==ref['target']==proof['ref'] and ref['seed']==[233,9941]
        assert cy['version']==neo['version']==ref['version']=='02f0899d78e3'
        assert cy['transport']['backend']=='GPU' and cy['transport']['rt']=='ON' and cy['transport']['res']==[1920,1080]
        assert cy['rows'][0]['spp']==32 and cy['rows'][0]['seed']==x['seed']==seed
        assert cy['rows'][0]['ms']==x['cy_ms'] and [row['ms'] for row in neo['rows']]==x['ms']
        assert all(len(x[m])==3 and min(x[m])>0 for m in ['ms','cy_ms'])
        assert x['quality'] and x['neo']['noise_pct']<=x['cycles']['noise_pct']
        assert all(abs(x[m]['bias_pct'])<=2 and x[m]['worst_pct']<=3 and not x[m]['negative'] for m in ['cycles','neo'])
        c=[v for v in crops if int(v['seed'])==seed]
        assert len(c)==8 and all(v['grad_ok']=='False' for v in c)
        times.append(dict(label=lab,owner=x['owner'],seed=seed,cap=x['cap'],cy_warm=statistics.median(x['cy_ms'][1:]),
           neo_warm=statistics.median(x['ms'][1:]),**{eng+'_'+m:x[eng][m] for eng in ('cycles','neo') for m in ('noise_pct','bias_pct','worst_pct')},
           error_ok=sum(v['error_ok']=='True' for v in c),grad_ok=0,valid=False))
table(r/'barcelona-seeds.csv',times)
for key in ('candidate','hard7d92a8'):
    tests=obj(r/('host-'+key)/'suites.json')
    assert all(v['count'] and v['rc']==0 and not v['skipped'] for v in tests)
    assert sum(v['count'] for v in tests)==(492 if key=='candidate' else 496)
    for kind in ('product','physics'):
        for label,n in [('common',45),('needle',6)]:
            rows=read('physics-cpu/'+key+'-'+kind+'-'+label+'.csv')
            assert len(rows)==n and all(x['passed']=='True' for x in rows)
checks=read('chain.csv')+read('late-chain.csv')
assert len(checks)==16 and len({t['commit'] for t in checks})==16
fields='phone perfume speaker classroom monster volume water animation spring junk lone-monk barcelona-pavilion racing-car scanlands'.split()
matrix=[]
for t in checks:
    stage=t['stage']
    changed=sp.check_output(['git','diff','--name-only',st[t['parent']],st[stage]]).decode().splitlines()
    runtime=any((x.startswith('crates/') or x.startswith('bench/')) and not x.endswith(('.md','.json')) and not Path(x).name.startswith('test_') for x in changed)
    reason='no render delta' if not runtime else 'pending paired test'
    matrix.append(dict(**t,tree=st[stage],host_tests=sum(int(a['tests']) for a in host if a['stage']==stage),runtime_or_harness=runtime,
                         default='unchanged',**{k:reason for k in fields}))
table(r/'regression.csv',matrix)
audit=dict(leases=len(queue),seconds=sum(t['hold'] for t in queue),longest=max(t['hold'] for t in queue),queue_seconds=sum(t['wait'] for t in queue),
   artifacts=files,requests=ncmd,device_faults=4,final_streak=streak,stopped=True,ancestry=39,builds=len(st),changes=len(matrix),
   paired_deltas=0,allowed_defaults=0,internal_pass=0,extra_pass=0,geomean=None,worst=None)
print(audit)
(r/'review.json').write_text(json.dumps(audit,indent=2)+'\n')
