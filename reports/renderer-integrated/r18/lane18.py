"""One registered FIFO ticket per scene. An active competing job quarantines its draw."""
from pathlib import Path
import os,sys,subprocess as sp,json,hashlib,time,statistics,re,math,traceback
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(Path(__file__).resolve().parent),str(root/'bench/integrated'),str(root/'bench/core'),str(root/'.integrate')]
sys.path.insert(1,str(root/'.integrate/rr15'))
import locked as api
from studio_guard16 import Monitor
api.workers=Monitor()
from peer16 import observe
api.competitors=observe(api.competitors)
from check_only13 import tests_only
from scene_profile import from_file,flag,require_effective,settings,CONTROLS,LIMITS
from product_controls import check
from metrics13 import load,score,passes
import numpy as np
report=api.REPORT
o=report/'integrated/r15'
old=report/'integrated/r12'
owner=os.environ.get('INTEGRATED_LOCK_OWNER','')
head=(o/'revision.txt').read_text().strip()
binary=root/'target/r15bench/gpu_bench'
import release_policy as policy
blender=Path('/Applications/Blender.app/Contents/MacOS/Blender')
def write(j,p):
    Path(p).write_text(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(Path(p).read_text())
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def log(*args):print(time.ctime(),*args,flush=True)
def timeleft():
    if not owner or api.LOCK.read_text().strip()!=owner:raise RuntimeError('lease lost')
    return min(float(os.environ['INTEGRATED_STOP_AT']),api.LOCK.stat().st_mtime+budget)-time.time()
def eligibility():
    # Never substitute a CPU-coincident measurement for an exclusive pair.
    active=False
    end=time.monotonic()+9
    while True:
        competitors=api.workers.screen(api.quiet.competing())
        if competitors:
            unknown=tests_only(competitors)
            if unknown:
                log('BUSY no dispatch',unknown);raise SystemExit(75)
            if not active:log('CPU peer, unscored observations only',competitors)
            active=True
        if time.monotonic()>=end:break
        time.sleep(1)
    return not active
def launch(folder,cmd,env=None,limit=None,stdin=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'run.log').exists()
    clean={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_','BENCH_','CYCLES_','DENOISE','SEED','PHYS_'))}
    clean.update({k:str(v) for k,v in (env or {}).items()})
    clean.update(NB_BENCH_STOP_ON_RESET='1',NEOBLENDER_DAEMON='0',PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='1')
    clean['INTEGRATED_STOP_AT']=str(int(time.time()+min(timeleft()-2,limit or 560)))
    args=list(map(str,cmd))
    if Path(args[0]).name.startswith(('instanced','production')):
        from risk14 import project_guard
        project_guard(binary.parent,args,clean)
    info=dict(command=args,owner=owner,head=head,exclusive_preflight=eligible,flags=env or {},program=digest(cmd[0]))
    write(info,folder/'request.json')
    log('start',folder.name,round(timeleft()),'remaining')
    child=[sys.executable,str(Path(__file__).resolve()),'inside','official' if eligible else 'diagnostic',*args]
    job=sp.run(child,env=clean,capture_output=True,text=True,input=stdin)
    text=job.stderr+'\n'+job.stdout
    (folder/'run.log').write_text(text)
    if job.returncode or re.search(r'(?mi)^DISCARD|GPU Hang|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry',text):
        log('EXCLUDED',folder.name,job.returncode,text[:128],text[-260:])
        raise SystemExit(job.returncode or 76)
    assert ' lock '+owner+' ' in text and ' end '+owner+' 0' in text
    return job
def reference(name):
    base=(report/'integrated/r11' if name=='perfume_glass' else o if name=='speaker_light' else old)/'references'/name
    r=read(base/'receipt.json')
    src=from_file(o,name)
    assert digest(src['path'])==src['sha256']==r['source']
    assert r['args']['spp']==8192 and len(set(r['offsets']))==len(r['chunks'])==8192//r['args']['chunk'] and all(k>=0 and k%r['args']['chunk']==0 for k in r['offsets'])
    assert r['row']['device']=='METAL' and not r['row']['adaptive'] and r['row']['denoiser']=='NONE'
    assert r['row']['blender']==src['blender']
    check(r['row']['transport'],src)
    assert all(digest(base/'chunks'/k)==h for k,h in r['chunks'].items())
    if name=='speaker_light':
        assert r['reducer']==digest(root/'.integrate/rr15/pixels14.py')
        assert [x['offset'] for x in r['row']['decoded']]==r['offsets']
        assert [x['pixels'] for x in r['row']['decoded']]==r['args']['expected_pixels']
        assert len(set(r['args']['expected_pixels']))==16 and r['row']['untimed_reference']
        assert hashlib.sha256(np.load(base/'common.npy')).hexdigest()==r['args']['expected_mean']
    assert digest(base/'common.npy')==r['linear'] and digest(base/'common.png')==r['png']
    return base
def compare_record(folder,timed,tag,flags,raw,png,source,cap,seed):
    lin=load(raw,ref.shape);rgb=load(png,disp.shape)
    item=dict(head=head,owner=owner,clean=eligible,tag=tag,seed=seed,cap=cap,scene=name,
              input=digest(source),reference=digest(ref_path/'common.npy'),raw=digest(raw),display=digest(png),
              linear=score(lin,ref),image=score(rgb,disp),flags=flags,row=timed)
    write(item,folder/'record.json')
    log('result',tag,seed,cap,round(timed['warm_ms'],2),str(timed['denoiser']),round(item['linear']['noise_pct'],4),round(item['linear']['bias_pct'],3))
    return item
def cycles():
    folder=base/'cycles'
    src=Path(saved['path'])
    c=dict(direct_wall=True,out=str(folder),stem=name,integration_audit=True,capture_linear=True,w=1280,h=720,
           denoiser='OPENIMAGEDENOISE',device='METAL',adaptive=True,mode='still',spp=[cycap],runs=4,dither=0)
    if name=="phone_dark":c["threshold"]=.05
    cmd=[blender,'-b','--factory-startup','-Y',src,'--python-exit-code','1','-P',root/'.integrate/rr18/src/bench/cycles_gpu_bench.py','--',json.dumps(c)]
    q=launch(folder,cmd,dict(CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1))
    t,=[json.loads(s[11:]) for s in q.stdout.splitlines() if s.startswith('CYCLESJSON ')]
    check(t['transport'],saved)
    assert t['device']=='METAL' and t['blender']==saved['blender'] and t['gpus']==t['transport']['metal']
    assert t['version']=='02f0899d78e3' and t['sample_cap']==t['spp']==cycap and t['denoise_gpu']
    assert t['adaptive'] and (name!='phone_dark' or math.isclose(t['threshold'],.05,abs_tol=1e-7))
    assert len(t['measured_ms'])==3 and min(t['measured_ms'])>0 and statistics.median(t['measured_ms'])==t['warm_ms']
    return compare_record(folder,t,'cycles',{},folder/f'{name}_{cycap}spp.f32',Path(t['png']),src,cycap,t['transport']['seed'])
def require_metal_filter(flags,t):
    if flags.get('NB_OIDN_DEVICE')!='metal' or t.get('device')!='metal' or t.get('denoiser')!='oidn-quality-metal':
        raise RuntimeError('excluded non-Metal trace or denoiser '+str(t.get('denoiser')))
    if t.get('denoise') is not True or t.get('denoise_ms',0)<=0:
        raise RuntimeError('no completed standard denoise')

def neo(tag,cap,seed,options):
    src=report/'round1/scenes'/f'{name}.nb'
    folder=base/f'{tag}-{cap}-{seed}'
    if name=='speaker_light' and cap==128 and seed in (233,2027):raise ValueError('retired')
    from risk14 import glass_guard
    glass_guard(name,cap)
    flags=dict(NB_DEVICE='gpu',BENCH_REQUIRE_GPU=1,BENCH_DEVICE='gpu',DENOISE=1,NB_BENCH_LINEAR=1,
               NB_WAVEFRONT=1,NB_RENDER_CORE=1,NB_DENOISER='quality',NB_OIDN_DEVICE='metal',NB_PHYSICS_REFERENCE=0,
               NB_CORE_DIFFUSE=0,NB_DEBUG=1,RAYON_NUM_THREADS=5,NB_OIDN_PREFILTER='accurate')
    flags.update(options);flags.update(SEED=seed)
    strict=str(flags['NB_PHYSICS_REFERENCE'])=='1'
    if not strict:flags['NB_SCENE_TRANSPORT']=flag(saved)
    else:flags.pop('NB_OIDN_PREFILTER',None)
    assert binary.name==policy.select_backend(src)
    policy.validate_product(flags,1280,720,cap,seed)
    cmd=[binary,'still',src,'1280','720',cap,'4',folder]
    q=launch(folder,cmd,flags)
    t,=[json.loads(s) for s in q.stdout.splitlines() if s.startswith('{')]
    hot,=[json.loads(s[10:]) for s in q.stderr.splitlines() if s.startswith('BENCH_HOT ')]
    assert t['device']=='metal' and t['scene']==name and t['spp']==hot['cap']==cap and hot['seed']==seed
    assert len(hot['ms'])==3 and min(hot['ms'])>0 and t['warm_ms']==statistics.median(hot['ms'])
    if not strict:
        require_effective(q.stderr,saved)
        require_metal_filter(flags,t)
    checks=[list(map(int,m)) for m in re.findall(r'nb: active (\d+)/(\d+) after (\d+)',q.stderr)]
    last=[]
    for count,pixels,step in checks:
        if last and step<=last[-1][0]:last=[]
        last.append([step,count,pixels])
    eff=None
    if last and all(x[2]==1280*720 for x in last):
        eff=last[0][0]+sum((b[0]-a[0])*a[1]/a[2] for a,b in zip(last,last[1:]+[[cap]]))
    elif str(flags.get("NB_ADAPTIVE"))=="0":eff=cap
    t.update(steps=hot,active=last,avg_spp=eff)
    return compare_record(folder,t,tag,flags,folder/f'{name}_{cap}spp.f32',Path(t['png']),src,cap,seed)
def require_budget(wall):
    if timeleft()<wall:
        log('no room for a complete trial');raise SystemExit(0)
if __name__=='__main__':
    action=sys.argv[1]
    if action=='inside':
        if sys.argv[2]=='diagnostic':
            original_check=api.quiet.competing
            api.quiet.competing=lambda *a,**kw:tests_only(original_check(*a,**kw))
            print('UNSCORED, CPU peer during preflight',file=sys.stderr)
        elif sys.argv[2]!='official':raise ValueError('missing eligibility')
        if os.getenv('R17_LAYER_LIMITS'):
            from guard_multi17 import install
        else:
            from guard17 import install
        install(api)
        sys.exit(api.inside(sys.argv[3:],owner))
    raise SystemExit('use the registered release or pilot runner')
