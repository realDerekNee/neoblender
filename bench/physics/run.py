"""Run probes. One lease per small group, no throughput comparison."""
import os,sys,subprocess as sp,json,time,shutil
from pathlib import Path
from build import refs,here,work
from fixtures import build
def run(name,label='metal',keep=None,settings='',denoise=False,seeds=None,spp=None,custom=None,*,parent_lease=False):
    out=work/label/name
    out.mkdir(parents=True,exist_ok=True)
    d=build()
    if custom is not None: d['cases']=custom
    if keep:
        d['cases']={k:d['cases'][k] for k in keep.split()}
    if seeds:
        d['cases']={k+'_'+str(s):dict(v,seed=s) for k,v in d['cases'].items() for s in seeds}
    for v in d['cases'].values():
        v['denoise']=denoise
        if spp: v['spp']=spp
    env={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_')) or k=='NB_BENCH_LOCK'}
    env.update(RAYON_NUM_THREADS='5')
    gpu=label!='cpu'
    if gpu:
        env.update(NB_RENDER_CORE='1',NB_WAVEFRONT='1')
    for pair in settings.split():
        k,v=pair.split('='); env['NB_'+k]=v
    (out/'settings.json').write_text(json.dumps({k:v for k,v in env.items() if k.startswith('NB_')}))
    (out/'inputs.json').write_text(json.dumps(d))
    shutil.copy(work/(name+'.sha'),out/'revision.txt')
    cmd=[str(work/name),str(out/'inputs.json'),str(out),'metal' if gpu else 'cpu']
    if gpu and parent_lease:
        lock=Path(env.get('NB_BENCH_LOCK','/Users/dereknee/Documents/flowith-space/.gpu-bench.lock'))
        if int(lock.read_text())!=os.getppid():
            raise RuntimeError('The parent shell must own the GPU lease')
    elif gpu:
        cmd=['sh',str(here/'lock.sh')]+cmd
    print(label,name,flush=True)
    with (out/'run.log').open('w') as log,(out/'data.jsonl').open('w') as data:
        sp.run(cmd,env=env,check=True,stderr=log,stdout=data)
    log=(out/'run.log').read_text()
    if 'Metal retry' in log or 'unavailable' in log: raise RuntimeError(log)
    if label.startswith('cascade') and log.count('caustic-map')!=len(d['cases']): raise RuntimeError(log)
    if gpu and not parent_lease: time.sleep(2)
def stress():
    seeds=[17431,69061,91387]
    keep='area bounce direct di32 cornell port2 port60'
    recipe='ADAPTIVE=0.01 DENOISER=quality CORE_LOBES=1 CORE_FOCUS=12 CORE_REFINE=80 CORE_SURROUND=8 CORE_EARLY_SPAN=1 CORE_DIFFUSE=0 CORE_AUX=selective CORE_ROI=16 CORE_GLASS_AUX=albedo CORE_DIM=0 CORE_RECT=0 CORE_STABLE=0 CORE_DARK=0'
    for label,settings,den in [('fixed','',False),('adapt',recipe,False),('beauty',recipe,True)]:
        run('renderer-core',label,keep,settings,den,seeds,160)
    run('renderer-core','off','di16 di17 di32 di65','CORE_DI=off',False,seeds,128)
    opts='CAUSTICS_SHARP=1 CAUSTICS_DELTA=1'
    run('renderer-caustics','sharp','clamp100 clamp1 matched roughglass port2 port60 bounce direct',opts,False,seeds,512)
    for label,n,sigma in [('cascade',128,5),('cascade2',256,10)]:
        run('renderer-caustics',label,'port2 port60',opts+' CAUSTICS_TRANSPORT=cascade CAUSTICS_FUSED=1 CAUSTICS_K=4096 CAUSTICS_GRID='+str(n)+' CAUSTICS_SIGMA='+str(sigma),False,seeds,160)
if __name__=='__main__':
    if sys.argv[1]=='stress': stress()
    else:
        for name in sys.argv[2:] or refs:
            run(name,sys.argv[1])
