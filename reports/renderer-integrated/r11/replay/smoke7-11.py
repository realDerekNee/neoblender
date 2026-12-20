"""Untimed R7 admission. Keep every image, including failed comparisons, outside R11 certification."""
import sys,json,os,subprocess as sp,shutil,csv,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
sys.path[:0]=['bench/integrated','bench/production','bench/core']
from locked import REPORT,ROOT,LOCK,locked
from stills import digest,CORE,FLAGS,WATER,BLENDER
from scene_profile import CONTROLS,LIMITS,flag,from_file,require_effective,require_saved
o=REPORT/'integrated/r11'
z=o/'post-r7'
f=z/'scenes'
f.mkdir(parents=True,exist_ok=True)
head=(z/'revision.txt').read_text().strip()
assert sp.check_output(['git','rev-parse','HEAD'],text=True).strip()==head
old=ROOT/'target/intbin11'
new=ROOT/'target/intbin11r7'
probe=ROOT/'.integrate/r7-r11/.audit/target/release/examples'
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(LOCK.stat().st_mtime+540,float(os.environ['INTEGRATED_STOP_AT'])-12)-time.time()
def run(log,cmd,flags):
    assert not log.exists(),log
    env={k:v for k,v in os.environ.items() if not k.startswith(('NB_','HB_','BENCH_'))}
    env.update({k:str(v) for k,v in flags.items()})
    print(time.ctime(),int(left()),log.name,flush=True)
    r=locked(cmd,capture_output=True,text=True,env=env)
    log.write_text(r.stderr+'\n'+r.stdout)
    if r.returncode==76 or 'kIOGPU' in r.stderr:raise SystemExit(76)
    r.check_returncode()
    return r
def save(name,exe,params,images,extra={}):
    rec=dict(scene=name,head=head,executable=digest(exe),flags={k:str(v) for k,v in params.items()},
        files={str(p.relative_to(f)):digest(p) for p in images},**extra)
    (f/(name+'.json')).write_text(json.dumps(rec,indent=2))
def real(name):
    base=ROOT/'target/production'/name/'int11'
    dest=ROOT/'.integrate/r7-scene11'/name
    source=from_file(o,name)
    cy=json.loads((base/'cycles_32.json').read_text())
    require_saved(source,cy)
    recipe=next(a['recipe'] for a in csv.DictReader((o/'summary.csv').open()) if a['scene']==name)
    spp=32 if name=='classroom' else int(recipe[4:]) if recipe else 64
    template=base/f'neo_{spp}.json'
    light=json.loads(template.read_text())['light_sampling'] if template.exists() else 'auto'
    cfg=dict(chunks=1,height=1080,name=name,spp=spp,ref=False,runs=1,seed=42,part=0,parts=1,
          out=str(dest),tag='verify7',profile='scene',smooth_falloff=True,sun_sampling='split',light_sampling=light)
    assert not dest.exists()
    dest.parent.mkdir(exist_ok=True)
    sp.run(['cp','-cR',base,dest],check=True)
    p=dest/'scene.json'
    sc=json.loads(p.read_text())
    sc['cycles']={k:source[k] for k in CONTROLS+LIMITS+('caustics_reflective','caustics_refractive')}
    p.write_text(json.dumps(sc))
    raw=f/(name+'.f32')
    params=dict(NB_PHYSICS_REFERENCE=0,NB_RENDER_CORE=1,NB_ADAPTIVE=0,NB_CLAMP_INDIRECT=int(source['sample_clamp_indirect']>0),
             NB_FILTER_GLOSSY=int(source['blur_glossy']>0),RAYON_NUM_THREADS=5,PHYS_HDR=raw)
    if light!='auto':params['NB_STILL_GLOBAL_LIGHTS']=light
    exe=probe/'production'
    r=run(f/(name+'.log'),[exe,json.dumps(cfg)],params)
    row,=[json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith('RESULT ')]
    require_saved(source,dict(profile='scene',**row))
    assert row['device']=='metal' and row['seeds']==[42] and row['denoiser']=='oidn-quality-metal'
    png=f/(name+'.png')
    shutil.copy2(dest/'verify7.png',png)
    save(name,exe,params,[png,raw],dict(job=cfg,cycles=sc['cycles'],original=digest(base/'scene.json'),capture=digest(p),
        settings={k:row[k] for k in ('path_limits','controls','source_controls','denoiser','seeds','device','width','height')}))
def product(name):
    seed=int(name.split('-')[-1])
    s='perfume_glass'
    r=json.loads((o/'stills'/f'{s}-fixed640-{seed}'/'result.json').read_text())
    flags=r['flags']
    raw=f/(name+'.f32')
    flags['PHYS_HDR']=raw
    cmd=r['command']
    assert digest(cmd[2])==r['input_sha256'] and flags['NB_SCENE_TRANSPORT']==flag(from_file(o,s))
    dst=f/name
    exe=probe/'gpu_bench'
    out=run(f/(name+'.log'),[exe,*cmd[1:-2],'1',dst],flags)
    require_effective(out.stderr,from_file(o,s))
    trial=json.loads(out.stdout)
    assert trial['device']=='metal' and trial['spp']==640 and trial['denoiser']=='oidn-quality-metal'
    save(name,exe,flags,[Path(trial['png']),raw],dict(input=r['input_sha256'],seed=seed,spp=640))
def volume():
    sys.path.insert(0,'bench/volume/v2')
    from products import shot
    scene=f/'035.nb'
    scene.write_text(shot('phone',35/59))
    path=f/'volume-scene.json'
    path.write_bytes(sp.check_output([new/'volume_ir',scene]))
    jf=z/'volume-controls.json'
    opts=dict(NB_VOLUME_PROFILE='scene',INTEGRATED_VOLUME_SETTINGS=jf,INTEGRATED_CAPTURE_ONLY=1)
    run(f/'volume-settings.log',[BLENDER,'-b','--factory-startup','-Y','--python-exit-code','1','-P','bench/volume/v2/ref_blender.py',
        '--',path,f,'640','1','0','1'],opts)
    saved=from_file(z,'volume')
    if any(saved[k]>0 for k in CONTROLS[:2]):
        (f/'volume.skip').write_text('Clamped fog excluded. Controls captured only.\n')
        return
    small('volume',scene,saved)
def small(name,scene=None,saved=None):
    saved=saved or from_file(o,name)
    scene=scene or (REPORT/'round1/film/film.nb' if name=='film' else ROOT/'bench/caustics/water.nb' if name=='water' else REPORT/f'round1/scenes/{name}.nb')
    flags=dict(FLAGS,NB_ADAPTIVE=0,NB_SCENE_TRANSPORT=flag(saved),SEED=365)
    if name=='water':flags.update(WATER)
    elif name=='film':flags.update(ONLY_EVERY=1,TEMPORAL=1)
    else:flags.update(NB_OIDN_PREFILTER='accurate')
    anim=name=='film'
    w,h=('1280','720') if name in ('phone_dark','speaker_light') else ('640','360')
    # Same seeds and dimensions. No timings are accepted here.
    spp=64 if name=='water' else 16 if anim else 32
    for key,binpath in [('prior',old),('port',new)]:
        exe=binpath/'gpu_bench'
        ident=name+'-'+key;dst=f/ident
        out=run(f/(ident+'.log'),[exe,'anim' if anim else 'still',scene,w,h,str(spp),*([dst,'90'] if anim else ['1',dst])],flags)
        trial=json.loads(out.stdout)
        require_effective(out.stderr,saved)
        if anim:assert trial['frames']==3 and trial['used_gpu']
        else:assert trial['device']=='metal' and trial['denoiser']=='oidn-quality-metal'
        files=sorted(dst.glob('*.png'))
        assert len(files)==(3 if anim else 1)
        save(ident,exe,flags,files,dict(input=digest(scene),spp=spp,renderer=head if key=='port' else (o/'revision.txt').read_text().strip()))
def compare(name):
    src=from_file(o,name)
    assert digest(src['path'])==src['sha256']
    prog=ROOT/'.integrate/cycle-check7-11.py'
    rr=run(f/(name+'-check.log'),[BLENDER,'-b','--factory-startup','-Y',src['path'],'--python-exit-code','1',
        '-P',prog,'--',f,name,z,ROOT],{})
    rec,=[json.loads(l.split(' ',1)[1]) for l in rr.stdout.splitlines() if l.startswith('CYCLES_CHECK ')]
    assert len(rec['images'])==(3 if name=='film' else 1) and rec['source']==src['sha256']
    assert all(digest(f/i['path'])==i['sha256'] for i in rec['images'])
    rec['script']=digest(prog)
    (f/(name+'-check.json')).write_text(json.dumps(rec,indent=2))
for name in sys.argv[1:]:
    if name.startswith('check-'):
        n=name[6:]
        if left()<34 or not (f/(n+'-port.json')).exists():continue
        try:compare(n)
        except Exception:
            import traceback
            (f/(name+'.error')).write_text(traceback.format_exc())
        continue
    reserve=36 if name=='classroom' else 32 if name=='monster' or name.startswith('perfume-') else 19
    if left()<reserve:continue
    if (f/(name+'.log')).exists() or (f/(name+'-prior.log')).exists():continue
    try:
        if name in ('classroom','monster'):real(name)
        elif name.startswith('perfume-'):product(name)
        elif name=='volume':volume()
        else:small(name)
    except Exception:
        import traceback
        (f/(name+'.error')).write_text(traceback.format_exc())
        print('check',name,flush=True)
