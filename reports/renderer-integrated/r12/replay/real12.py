"""Independent subprocesses within a single FIFO lease. Only standard quality are timed candidates."""
from pathlib import Path
import json, hashlib, time, sys, os, subprocess as sp, statistics, shutil
sys.path[:0]=['bench/integrated','bench/production']
from locked import ROOT, REPORT, locked, LOCK
from scene_profile import from_file,require_saved,settings
sys.path.insert(0, "bench/production")
from run import light_proposal,require_panoramas,require_scene_transport
s=sys.argv[1]
assert s in ('classroom','monster')
require_scene_transport(os.environ)
o=REPORT/'integrated/r12'
d=o/'profile'/s
b=ROOT/'target/production'/s/'int12'
p=o/'production'/s
for t in (p,d): t.mkdir(exist_ok=True,parents=True)
saved=from_file(o,s)
assert saved['min_light_bounces']==saved['min_transparent_bounces']==0
def preflight():
    sp.run([sys.executable,('.integrate/precheck12.py' if os.getenv('R12_UNSCORED')=='1' else '.integrate/pre8.py')],check=True)
def shell(args):
    mode=['bench/integrated/locked.py','production']
    if os.getenv('R12_UNSCORED')=='1':
        assert args==['capture'] and len(sys.argv)==2
        mode=['.integrate/nonscore12.py','capture']
    return sp.run([sys.executable,*mode,*args,s,'--height','1080','--round','int12','--fresh'],text=True,stdout=sp.PIPE,stderr=sp.STDOUT)
if not (b/'capture_scene.json').exists():
    for attempt in range(2):
        res=shell(['capture'])
        print(res.stdout,flush=True)
        if not res.returncode:break
        # Allow a wholly new, untimed export only after a clean exit and a
        # monitor discard. Render trials and device failures never get retried.
        stop=min(float(os.environ['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+550)
        if (attempt or time.time()+135>=stop or 'end '+os.environ['INTEGRATED_LOCK_OWNER']+' 0' not in res.stdout or
                not any(line.startswith('DISCARD {') and line.endswith('} None') for line in res.stdout.splitlines()) or
                any(x in res.stdout.lower() for x in ('metal command buffer error','gpu hang','kiogpu','retrying','fallback'))):
            res.check_returncode()
        dest=ROOT/'.integrate/rejected12'/('export-'+s+'-'+os.environ['INTEGRATED_LOCK_OWNER'])
        assert not dest.exists() and not (b/'capture_scene.json').exists()
        b.rename(dest)
        preflight()
    assert (b/'capture_scene.json').exists()
proposal=light_proposal(require_panoramas(b))
for ext in ['json','log']:shutil.copy2(b/('capture_scene.'+ext),p)
os.nice(12)
def stage(k):
    assert not os.getenv('R12_UNSCORED')
    measured=k.isdigit()
    tag='neo_'+k if measured else 'cost_'+k
    out=(b if measured else d)
    log=out/(tag+'.log')
    path=out/(tag+'.json')
    if path.exists():
        require_saved(saved,json.loads(path.read_text()))
        return
    assert not log.exists(),log
    job=dict(chunks=1,height=1080,name=s,spp=int(k) if measured else 32,ref=False,runs=1 if k=='histogram' else 3,
             seed=42,part=0,parts=1,out=str(b),tag=tag,profile='scene',smooth_falloff=True,
             sun_sampling='split',light_sampling=proposal)
    env=dict(os.environ,NB_PHYSICS_REFERENCE="0",NB_BENCH_MEASURE_LAUNCH="1",NB_BENCH_TIMEOUT_S="120",
             NB_RENDER_CORE="1",NB_ADAPTIVE="0",RAYON_NUM_THREADS="5",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="3",
             NB_CORE_DIAGNOSTICS="encoders",NB_CLAMP_INDIRECT=str(int(saved["sample_clamp_indirect"]>0)),NB_FILTER_GLOSSY=str(int(saved["blur_glossy"]>0)))
    if os.getenv('INTEGRATED_SMALL_BANDS')=='1':
        env['NB_CORE_BANDS']='small'
        job['band_policy']='small'
    if os.getenv('INTEGRATED_PACED')=='1':
        job['paced']=True
        env.update(NB_CORE_PACED='1',NB_BENCH_TIMEOUT_S='360')
    if not measured:env['NB_STILL_STAGE_PROBE']=k
    if proposal!='auto':env['NB_STILL_GLOBAL_LIGHTS']=proposal
    cmd=[ROOT/'target/intbin12/production',json.dumps(job)]
    print(time.ctime(),'start',s,k,flush=True)
    for i in range(2):
        r=locked(cmd,env=env,capture_output=True,text=True)
        if r.returncode!=75:break # preflight before launch only
        print(r.stderr,flush=True);preflight()
    log.write_text(r.stderr+'\n'+r.stdout)
    if r.returncode:
        print(r.stderr[-1400:],flush=True)
        if r.returncode==75 or (r.returncode==76 and 'DISCARD {' in r.stderr and r.stderr.strip().endswith('None')):
            print('no data after competition',k,flush=True)
            preflight()
            return
        r.check_returncode()
    if not measured:assert 'diagnostic stage='+k in r.stderr
    row,=[json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith('RESULT ')]
    record=dict(job,**row)
    require_saved(saved,record)
    assert row['device']=='metal' and row['height']==1080 and row['seeds']==[42]*job['runs']
    assert len(row['trace_ms'])==job['runs'] and min(row['trace_ms'])>0
    assert row['denoiser']=='oidn-quality-metal',row['denoiser']
    record['diagnostic_only']=not measured
    img=b/(tag+'.png')
    record['png_sha256']=hashlib.sha256(img.read_bytes()).hexdigest()
    if k=='histogram':
        hist,=[json.loads(l.split(' ',1)[1]) for l in r.stderr.splitlines() if l.startswith('NB_BOUNCE_HIST ')]
        assert len(hist)==136 and hist[0]==row['width']*row['height']*job['spp'] and sum(hist[:32])==sum(hist[32:64])
        record['histogram']=dict(hop=hist[:32],depth=hist[32:64],terminal=hist[64:96],roulette=hist[96:128],maxima=hist[128:134])
    path.write_text(json.dumps(record,indent=2)+'\n')
    if measured:
        for x in (path,log,img):shutil.copy2(x,p)
    else:shutil.copy2(img,d)
    print(time.ctime(),s,k,row['denoiser'],row['ms'],row['denoise_ms'],flush=True)
for k in sys.argv[2:]:
    assert k.isdigit() or k=='histogram'
    stage(k)
