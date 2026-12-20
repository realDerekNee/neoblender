"""Two separate cost diagnostics. Never emit scored trials or extrapolated timings."""
import sys, os, subprocess as sp, time, json, random, math
from pathlib import Path
sys.path[:0]=['bench/integrated']
from locked import LOCK,REPORT,ROOT,locked
from scene_profile import from_file,require_saved,require_effective
from stills import digest
if os.getenv('R12_UNSCORED')=='1':
    from nonscore12 import validation as locked
o=REPORT/'integrated/r12'
d=o/'hops'
bins=ROOT/'.integrate/hop12/target/release/examples'
head=(o/'revision.txt').read_text().strip()
assert (d/'revision.txt').read_text().strip()==head
sp.run(['shasum','-a256','-c',d/'examples.sha256'],check=True)
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(LOCK.stat().st_mtime+550,float(os.environ['INTEGRATED_STOP_AT'])-8)-time.time()
def dump(name,r):
    (d/(name+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False))
def probe(name,cmd,flags):
    log=d/(name+'.log')
    assert not log.exists()
    print(time.ctime(),name,'trace probe',int(left()),flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_','BENCH_'))}
    env.update({k:str(v) for k,v in flags.items()})
    env.update(NB_BENCH_STOP_ON_RESET='1',NB_BENCH_MEASURE_LAUNCH='1',NB_BENCH_TIMEOUT_S='390')
    dump(name+'-job',dict(command=list(map(str,cmd)),flags=flags,base=head,sha=digest(cmd[0]),owner=os.environ['INTEGRATED_LOCK_OWNER'],diagnostic_only=True))
    result=locked(cmd,env=env,capture_output=True,text=True)
    log.write_text(result.stderr+'\n'+result.stdout)
    result.check_returncode()
    return result
def monster():
    if left()<150:
        print('deferred hops',left());return
    b=ROOT/'target/production/monster/int12'
    saved=from_file(o,'monster')
    sys.path.insert(0,'bench/production')
    from run import require_panoramas,light_proposal
    proposal=light_proposal(require_panoramas(b))
    if (b/'neo_64.json').exists():
        source=json.loads((b/'neo_64.json').read_text())
        require_saved(saved,source)
        assert proposal==source['light_sampling']
    else:
        from scene_profile import settings
        assert (b/'capture_scene.json').exists() and os.getenv('R12_UNSCORED')=='1'
        source=dict(light_sampling=proposal,chunks=1,height=1080,name='monster',ref=False,seed=42,part=0,parts=1,out=str(b),profile='scene',smooth_falloff=True,sun_sampling='split',controls=settings(saved)[0])
        print('untimed probe input from saved scene and fresh capture',flush=True)
    # Every cut in a sweep uses the same samples. A separate counter pass
    # identifies the last active query, not just the last non-null bounce.
    job={k:source[k] for k in 'chunks height name ref seed part parts out profile smooth_falloff sun_sampling light_sampling'.split()}
    job.update(tag='hop_count',spp=2,runs=1)
    flags=dict(NB_PHYSICS_REFERENCE=0,NB_RENDER_CORE=1,NB_ADAPTIVE=0,RAYON_NUM_THREADS=5,OMP_NUM_THREADS=3,OPENBLAS_NUM_THREADS=1,NB_CORE_DIAGNOSTICS='encoders',NB_CLAMP_INDIRECT=int(source['controls'][1]>0),NB_FILTER_GLOSSY=int(source['controls'][2]>0))
    if source['light_sampling']!='auto':flags.update(NB_STILL_GLOBAL_LIGHTS=source['light_sampling'])
    def run(name,j,exe,env):
        r=probe(name,[exe,json.dumps(j)],env)
        rec,=[json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith('RESULT ')]
        assert rec['device']=='metal' and rec['seeds']==[42]*j['runs'] and rec['height']==1080
        require_saved(saved,dict(profile='scene',**rec))
        return r.stderr,rec
    if (d/'monster-count.json').is_file():
        assert (d/'monster-count-job.json').exists()
        original=json.loads((d/'monster-count-job.json').read_text())
        assert original['base']==head and json.loads(original['command'][-1])==job
        assert original['sha']==digest(ROOT/'target/intbin12/production')
        assert original['flags']==dict(flags,NB_STILL_STAGE_PROBE='histogram')
        h=json.loads((d/'monster-count.json').read_text())['paths']
    else:
        log,observed=run('monster-count',job,ROOT/'target/intbin12/production',dict(flags,NB_STILL_STAGE_PROBE='histogram'))
        h,=[json.loads(l.split(' ',1)[1]) for l in log.splitlines() if l.startswith('NB_BOUNCE_HIST ')]
        assert len(h)==136 and h[0]==observed['width']*observed['height']*job['spp'] and sum(h[:32])==sum(h[32:64])
        dump('monster-count',dict(paths=h[:32],depth=h[32:64],terminal=h[64:96],roulette=h[96:128],maxima=h[128:134]))
    last=max(i for i,v in enumerate(h[:32]) if v)
    assert last<31
    ends=list(range(3*(last+1)+1))
    orders=[ends,ends[::-1]]
    # Counterbalance time order and keep the median of within-sweep differences.
    rng=random.Random(8724)
    for _ in range(3 if left()>380+5.25*len(ends) else (1 if left()>35+3*len(ends) else 0)):
        rev=ends.copy();rng.shuffle(rev);orders.append(rev)
    cuts=[999]+[x for order in orders for x in order]+[999]
    job.update(runs=len(cuts),tag='hop_cut')
    dump('monster-order',dict(spp=job['spp'],orders=orders,last=last))
    log,_=run('monster',job,bins/'production',dict(flags,NB_DEBUG=1,NB_HOPS12=','.join(map(str,cuts))))
    data=[l.split()[1:] for l in log.splitlines() if l.startswith('HOPS_FUSED ')]
    assert [int(t[0]) for t in data]==cuts and all(math.isfinite(float(t[1])) and float(t[1])>0 and int(t[2])>0 for t in data)
    dump('monster-raw',dict(records=[[int(c),float(v),int(n)] for c,v,n in data],orders=orders,spp=job['spp']))
    print(time.ctime(),last,len(cuts),left())
def perfume():
    if left()<48:
        print('deferred speed',left());return
    sub=d/'perfume'
    sub.mkdir(exist_ok=True)
    spec=o/'stills/perfume_glass-fixed640-365/result.json'
    if spec.is_file():
        v=json.loads(spec.read_text())
    else:
        from scene_profile import flag
        v=json.loads((o/'stills/phone_dark-fixed384-365/result.json').read_text())
        v['command'][2]=str(REPORT/'round1/scenes/perfume_glass.nb')
        v['flags']['NB_SCENE_TRANSPORT']=flag(from_file(o,'perfume_glass'))
    assert Path(v['command'][2])==REPORT/'round1/scenes/perfume_glass.nb'

    assert v['head']==head and v['flags']['NB_WAVEFRONT']==1 and v['flags']['NB_ADAPTIVE']==0
    cmd=v['command']
    cmd[0]=bins/'gpu_bench'
    cmd[5:]=['16','5',sub]
    env=dict(v['flags'],NB_PROFILE_PASSES=1)
    r=probe('perfume',cmd,env)
    require_effective(r.stderr,from_file(o,'perfume_glass'))
    row,=[json.loads(x) for x in r.stdout.splitlines() if x.startswith('{')]
    assert row['device']=='metal' and row['denoiser']=='oidn-quality-metal'
    raw=[json.loads(l.split(' ',1)[1]) for l in r.stderr.splitlines() if l.startswith('HOPS_WF ')]
    assert len(raw)>=4 and all(len(x)==64 and sum(map(sum,x))>0 for x in raw)
    dump('perfume-raw',dict(row=row,records=raw))
if sys.argv[1]=='hops':monster()
else:perfume()
