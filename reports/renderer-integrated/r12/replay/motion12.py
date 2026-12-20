from pathlib import Path
import os,sys,subprocess as sp,time,hashlib,json,csv
import numpy as np
sys.path.insert(0,'bench/integrated')
from locked import ROOT,REPORT,LOCK,locked
from stills import digest
from nonscore12 import validation as locked
out=REPORT/'integrated/r12/motion'
w=ROOT/'.integrate/motion12'
sp.run(['shasum','-a256','-c',out/'binaries.sha256'],check=True)
inputs=out/'integrated.json'
assert digest(inputs)=='6c3100722fdd654b2ba853f5780cd6b066f6581f956df152a86d70111aeef84a'
for alias,variant,engine,radius in [('source-r11','prior-upstream','video-10x',16),('merged-r11','prior-integrated','video-10x',16),('source-r12','upstream','video-10x',16),('merged-r12','integrated','video-10x',16),('denoise-r12','integrated','video-denoise',16),('source-r12-zero','upstream','video-10x',0),('merged-r12-zero','integrated','video-10x',0)]:
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    if time.time()+40>min(LOCK.stat().st_mtime+553,float(os.environ['INTEGRATED_STOP_AT'])):raise SystemExit(74)
    p=out/alias
    if (p/'receipt.json').is_file():continue
    p.mkdir(exist_ok=False)
    assert digest(out/(variant+'.json'))==digest(inputs)
    binary=w/variant/(engine+'-motion')
    env={k:v for k,v in os.environ.items() if not k.startswith(('NB_', 'HB_','BENCH_'))}
    env.update(NB_PHYSICS_REFERENCE='1',PHYS_SPEC=f'{radius},queue1',NB_VIDEO_DENOISE='temporal',NB_VIDEO_RGB='1',NB_ANIM_TRANSPORT_TIMINGS='1',NB_ANIM_TRANSPORT_RIGID='1')
    print(time.ctime(),'start motion',alias,flush=True)
    job=locked([binary,inputs,p],env=env,capture_output=True,text=True)
    if job.returncode==75:
        sp.run([sys.executable,('.integrate/precheck12.py' if os.getenv('R12_UNSCORED')=='1' else '.integrate/pre8.py')],check=True)
        assert not list(p.iterdir())
        job=locked([binary,inputs,p],env=env,capture_output=True,text=True)
    (p/'log.txt').write_text(job.stdout+job.stderr)
    if (job.returncode==76 and 'DISCARD {' in job.stderr and job.stderr.strip().endswith('None') and
            'end '+os.environ['INTEGRATED_LOCK_OWNER']+' 0' in job.stderr):
        # Quarantine the unscored diagnostic. On the same lease advance to
        # a different binary, never retry a discounted measurement.
        print('quarantine external activity',alias)
        dest=out.parent/'discarded'/('motion-'+os.environ['INTEGRATED_LOCK_OWNER']+'-'+alias)
        p.rename(dest)
        if time.time()+68<min(LOCK.stat().st_mtime+549,float(os.environ['INTEGRATED_STOP_AT'])):
            sp.run([sys.executable,('.integrate/precheck12.py' if os.getenv('R12_UNSCORED')=='1' else '.integrate/pre8.py')],check=True)
        else:break
        continue
    job.check_returncode()
    if engine=='video-denoise':
        sp.run(['ffmpeg','-y','-loglevel','error','-i',p/'candidate.mp4','-pix_fmt','rgba','-f','rawvideo',p/'candidate.rgba'],check=True)
    ids={}
    for name in ('reference','still','candidate'):
        f=p/(name+'.rgba')
        assert f.stat().st_size==17*128*192*4
        ids[name]=digest(f)
    ids.update(head=binary.with_suffix('.sha').read_text().strip(),binary=digest(binary),radius=radius,engine=engine,scene=digest(inputs),holder=os.environ['INTEGRATED_LOCK_OWNER'])
    (p/'receipt.json').write_text(json.dumps(ids,indent=2))
