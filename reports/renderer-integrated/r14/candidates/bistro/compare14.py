"""Pre-release, one project, one FIFO lease. Never imported by the published score path."""
from pathlib import Path
import sys,time,json,os,statistics,shutil,tempfile,hashlib,subprocess as sp
import numpy as np
sys.path.insert(0,str(Path.cwd()/'.integrate/rc14'))
import lane13 as l, delivery13 as a, delivery_large13 as large, production14 as prod
from metrics13 import score
from scene_profile import require_saved
a.verify()
assert l.owner==l.api.LOCK.read_text().strip() and l.o==a.MARK and not (l.o/'final').exists()
l.budget=300
proof=l.o/'candidates/bistro'
trial=l.root/'.integrate/bistro14'
key=sys.argv[1]
assert key in ('monster','classroom')
src,entry=large.source(l,key)
saved=l.from_file(l.o,key)
refpath=l.o/'production'/key
receipt=l.read(refpath/'receipt.json')
assert receipt['source']==saved['sha256'] and receipt['linear']==l.digest(refpath/'common.npy')
assert receipt['cross_db']>=40 and receipt['streams']['profile']=='scene'
ref=np.load(refpath/'common.npy').astype(float)
base=proof/('ab-'+key)
assert not (base/'lease.json').exists()
l.eligible=l.eligibility()
l.write(dict(owner=l.owner,exclusive=l.eligible,head=l.head,input=entry,reference=receipt['linear'],
             diagnostic_only=True,patch=l.digest(trial/'adapter.patch')),base/'lease.json')
if not l.eligible:raise SystemExit(75)
assert l.digest(trial/'adapter.patch')==(proof/'input.sha256').read_text().split()[0]
assert l.digest(trial/'bin/production')==(proof/'retained.sha256').read_text().split()[0]
sp.run(['git','apply','--reverse','--check','--directory=.integrate/bistro14',str(trial/'adapter.patch')],check=True)
initial=l.binary
basic=dict(NB_MATERIAL_NODES=1,NB_PACK_IMAGES=1,NB_LARGE_ATLAS=1,NB_CLAMP_INDIRECT=1,NB_PHYSICS_REFERENCE=0,INTEGRATED_FOOTPRINT='1')
def execute(folder,cmd,env):
    start=time.monotonic()
    r=l.launch(folder,cmd,env)
    item,=[json.loads(s[7:]) for s in r.stdout.splitlines() if s.startswith('RESULT ')]
    peak,=[tuple(map(int,s.split()[1:])) for s in r.stderr.splitlines() if s.startswith('MEMORY_BYTES ')]
    l.write(dict(result=item,peak=peak,wall=time.monotonic()-start),folder/'result.json')
    return item
def read(p):
    return np.fromfile(p,dtype='<f4').reshape(ref.shape).astype(float)
def capture(side,n):
    assert l.timeleft()>74 and shutil.disk_usage(base).free>1850*2**20
    root=base/(side+str(n));root.mkdir()
    env=dict(basic)
    l.binary=(trial/'bin/gpu_bench') if side=='B' else initial
    trace=l.binary.parent/'production'
    assert trace.is_file() and (side=='A' or l.digest(trace)==(proof/'retained.sha256').read_text().split()[0])
    def job(label,cmd):
        if label=='capture':
            pos=cmd.index('bench/production/capture.py')
            if side=='B':cmd[pos]=trial/'bench/production/capture.py'
        else:
            assert label=='trace' and cmd[0]==trace
        return execute(root/label,cmd,env)
    with tempfile.TemporaryDirectory(prefix='port-ab-',dir=trial) as folder:
        t=time.monotonic()
        path=Path(folder)
        renderer=prod.capture(l,key,src,root,path,st,job,env)
        export=time.monotonic()-t
        scene=l.read(path/'scene.json')
        if side=='B':assert scene['film_exposure']==src_control['film_exposure']
        times=renderer(32,'')
        pixel=root/'post/2.rgb'
        meta=l.read(root/'trace/result.json')['result']
        if side=='B':assert meta['film_exposure']==scene['film_exposure']
        record=dict(side=side,order=n,seed=17431,program=l.digest(trace),first=times[0],
            warm=statistics.median(times[1:]),times=times,export_s=export,pixels=l.digest(pixel),
            film_exposure=scene.get('film_exposure'),view_ev=scene['exposure'],tiles=l.read(root/'material-maps.json')['verified'],
            metrics=score(read(pixel),ref),trace=meta['trace_ms'],denoise=meta['denoise_ms'])
        l.write(record,root/'record.json')
        l.log(side,n,round(record['warm'],2),record['metrics']['noise_pct'])
        return record
def inspect(name,src):
    t=l.launch(base/('scope-'+name),[l.blender,'-b','--factory-startup','-Y','--disable-depsgraph-on-file-load','-t','3',src,'--python-exit-code','2','-P',proof/'inspect14.py'],limit=26)
    row,=[json.loads(s.split(' ',1)[1]) for s in t.stdout.splitlines() if s.startswith('PROBE_FEATURES ')]
    l.write(dict(row,source=l.digest(src)),base/('scope-'+name+'.json'))
    return row
src_control=inspect(key,src)
assert src_control['route']=='production' and l.digest(src)==saved['sha256'] and not src_control['state']['compositor']
mode,features=prod.route(l,src,base)
assert mode=='production' and features==src_control['state']
cmd=dict(dest=str(base/'cycles'),scene=key,src=str(src),backend='cycles',rigs=False,debug=False,compositor='project',profile='scene',sweep='32:17431:3')
q=execute(base/'cycles',[l.blender,'-b','--factory-startup','-Y','-t','6','--python-exit-code','1','-P','bench/huge/project.py','--',json.dumps(cmd)],basic)
st=q['transport']
assert st['backend']=='GPU' and st['rt']=='ON' and len(st['devices'])==1 and 'Apple M4 Pro' in st['devices'][0]
assert q['version']=='02f0899d78e3' and q['persistent'] and q['configured']==q['project_device']
assert all(st[k]==saved[k] for k in l.CONTROLS+l.LIMITS) and st['res']==[ref.shape[1],ref.shape[0]]
assert all(st[k]==features[k] for k in ('compositor','frame','camera'))
cy=base/'cycles/32-17431.rgb';row,=q['rows']
assert min(row['ms'])>0 and row['rgb_sha256']==l.digest(cy)
control=dict(ms=row['ms'],warm=statistics.median(row['ms'][1:]),metrics=score(read(cy),ref))
l.write(control,base/'control.json')
runs=[]
for n,side in enumerate('ABBA',1):
    if n==3 and (l.timeleft()<130 or shutil.disk_usage(base).free<2*2**30):break
    runs.append(capture(side,n))
    if n in (2,4):
        def median(s,k):
            return statistics.median(r[k] for r in runs if r['side']==s)
        stats={side:{k:median(side,k) for k in ('export_s','warm','first')} for side in 'AB'}
        changes={k:(stats['B'][k]/stats['A'][k]-1)*100 for k in stats['A']}
        l.write(dict(only_for_review=True,control=control,measurements=runs,medians=stats,delta_pct=changes),base/('pair-'+str(n)+'.json'))
        l.log('delta %',changes)

for test in ('before','after'):
    if l.timeleft()<24:break
    v=l.launch(base/test,[l.blender,'-b','--factory-startup','-Y','-t','2','--python-exit-code','3','-P',proof/'scalar14.py','--',test],limit=18)
    print([s for s in v.stdout.splitlines() if s.startswith('Atlas RGB')])
    assert ('EXPECTED_BASELINE_FAILURE' if test=='before' else 'CANDIDATE_PASS') in v.stdout
    assert 'GPU render' not in v.stdout
for name in ('classroom','spring','junk'):
    if name==key or l.timeleft()<30:continue
    inspect(name,large.source(l,name)[0])
