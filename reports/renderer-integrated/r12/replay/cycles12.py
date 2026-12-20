"""16 non-overlapping, independent 32-spp integrations per reference, one FIFO lease."""
import sys,os,json,time,shutil,subprocess as sp
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'bench/integrated')
from locked import locked,LOCK,ROOT,REPORT
from stills import BLENDER,digest
from scene_profile import from_file,require_saved,require_parts
if os.getenv('R12_UNSCORED')=='1':
    from nonscore12 import validation as locked
    assert sys.argv[2:]==['ref']
s=sys.argv[1]
assert s in ('classroom','monster')
o=REPORT/'integrated/r12'
b=ROOT/'target/production'/s/'int12'
p=o/'production'/s
for t in [b,p]:t.mkdir(parents=True,exist_ok=True)
saved=from_file(o,s)
src=Path(saved['path'])
assert digest(src)==saved['sha256'] and LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
head=(o/'revision.txt').read_text().strip()
assert head==sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')
def read(path):return json.loads(path.read_text())
def launch(cmd,env,log):
    assert not log.exists(),log
    for _ in range(3):
        res=locked(cmd,env=env,text=True,capture_output=True)
        if res.returncode!=75:break
        print(res.stderr[-220:])
        sp.run([sys.executable,('.integrate/precheck12.py' if os.getenv('R12_UNSCORED')=='1' else '.integrate/pre8.py')],check=True)
    log.write_text(res.stderr+'\n'+res.stdout)
    if res.returncode:print(res.stderr[-800:])
    if res.returncode==76 and "DISCARD {" in res.stderr and res.stderr.strip().endswith("None") and ("end "+os.environ['INTEGRATED_LOCK_OWNER']+" 0") in res.stderr:
        raise InterruptedError(log)
    res.check_returncode()
    return res
def draw(i,ref=True):
    n=(31017 if s=='classroom' else 41017)
    if ref and (o/"discarded"/s).exists(): n+=1000*sum(1 for a in (o/"discarded"/s).iterdir() if a.name.startswith(f"{i}-"))
    tag='cycles_512r' if ref else 'cycles_32'
    label=f'{tag}.p{i}' if ref else tag
    job=dict(name=s,out=str(b),spp=32,height=1080,ref=ref,profile='scene',parts=4 if ref else 1,
             part=i,chunks=4 if ref else 1,runs=1 if ref else 3,tag=tag,seed=n+4*i if ref else 42)
    path=b/(label+'.json')
    if path.exists():
        item=read(path)
        require_saved(saved,item)
        assert all(item[k]==v for k,v in job.items())
        return item
    cmd=[BLENDER,'-b','--factory-startup','-Y','--disable-depsgraph-on-file-load','-t','5',src,'--python-exit-code','2','-P','bench/production/cycles.py','--',json.dumps(job)]
    env=dict(os.environ,NB_BENCH_MEASURE_LAUNCH='1')
    if ref:env.update(CYCLES_METAL_SPECIALIZATION_LEVEL='0',CYCLES_METAL_DISABLE_BINARY_ARCHIVES='1')
    print(time.ctime(),s,label,'seed',job['seed'])
    try:
        res=launch(cmd,env,b/(label+'.log'))
    except InterruptedError:
        if not ref:raise
        folder=o/'discarded'/s/(str(i)+'-'+str(job['seed']))
        folder.mkdir(exist_ok=False,parents=True)
        for candidate in [b/(label+'.log'),b/f'{tag}.{i}.linear',*[b/(tag+'.'+k) for k in ['png','a.png','b.png']]]:
            if candidate.exists():candidate.rename(folder/candidate.name)
        print('isolate entire untimed reference',folder)
        if n>=(33017 if s=='classroom' else 43017) or min(float(os.environ['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+546)-time.time()<193:raise
        sp.run([sys.executable,('.integrate/precheck12.py' if os.getenv('R12_UNSCORED')=='1' else '.integrate/pre8.py')],check=True)
        return draw(i,True)
    r,=[json.loads(l[7:]) for l in res.stdout.splitlines() if l.startswith('RESULT ')]
    item=dict(job,**r)
    require_saved(saved,item)
    assert 'Apple M4 Pro' in str(item['device']) and len(item['device'])==1
    assert item['blender']==saved['blender'] and item['height']==1080 and item['denoise']!=ref
    assert item['seeds']==(list(range(n+4*i,n+4*i+4)) if ref else [42]*3)
    assert len(item['ms'])==(4 if ref else 3) and min(item['ms'])>0
    if ref:
        f=b/f'{tag}.{i}.linear'
        a=np.fromfile(f,'<f8').reshape((1080,item['width'],4))
        assert np.isfinite(a).all()
        item['linear_sha256']=digest(f)
    else:
        item['png_sha256']=digest(b/(tag+'.png'))
        shutil.copy2(b/(tag+'.png'),p)
    save(path,item)
    for ext in ['json','log']:shutil.copy2(b/(label+'.'+ext),p)
    print(time.ctime(),s,label,item['ms'])
    return item
def reference():
    tag='cycles_512r'
    if (b/(tag+'.json')).is_file():
        require_parts(saved,b,read(b/(tag+'.json')))
        return
    rows=[draw(i) for i in range(4)]
    assert len(set(x['linear_sha256'] for x in rows))==4
    for i,r in enumerate(rows):
        assert r['linear_sha256']==digest(b/f'{tag}.{i}.linear')
        for key in ('device','blender','frame','width','height','spp','exposure','controls','path_limits'):assert r[key]==rows[0][key]
    meta=dict(rows[0],chunks=16,reference_only=True,part=3)
    for k in ('ms','seeds'):meta[k]=[x for r in rows for x in r[k]]
    meta['linear_sha256']=[x['linear_sha256'] for x in rows]
    assert len(set(meta['seeds']))==16 and 42 not in meta['seeds']
    require_parts(saved,b,meta)
    path=b/(tag+'.json')
    save(path,meta)
    launch([BLENDER,'-b','--factory-startup','-Y','-t','3','--python-exit-code','2','-P','bench/production/verify_display.py','--',path],os.environ,p/'display.log')
    def load(q):return np.asarray(Image.open(q).convert('RGB'),np.float64)
    a,h=[load(b/f'{tag}.{i}.png') for i in ('a','b')]
    psnr=float(10*np.log10(255**2/np.mean((a-h)**2)))
    check=load(b/f'{tag}.blender.png')
    diff=abs(load(b/f'{tag}.png')-check)
    assert diff.max()<=1 and diff.mean()<.01,(diff.mean(),diff.max())
    meta.update(split_db=psnr,display_max=float(diff.max()),display_mae=float(diff.mean()),png_sha256=digest(b/f'{tag}.png'),head=head)
    save(path,meta)
    for ext in ['json','png','a.png','b.png']:shutil.copy2(b/(tag+'.'+ext),p)
    print(time.ctime(),s,'512 spp, independent 256 vs 256 dB',psnr)
if __name__=='__main__':
    if 'time' not in sys.argv:reference()
    if 'ref' not in sys.argv:draw(0,False)
