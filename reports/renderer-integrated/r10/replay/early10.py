"""Diagnostic only. Compare the same scratch binary with and without the optional early exit."""
import os,sys,json,time,hashlib,shutil,statistics
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,'bench/integrated')
from locked import locked,REPORT,ROOT,LOCK
from scene_profile import require_saved,from_file
d=REPORT/'integrated/r10'
audit=d/'early'
b=ROOT/'target/production/classroom/int10'
binfile=ROOT/'.integrate/early10/early-probe'
def read(p):return json.loads(p.read_text())
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert digest(binfile)==(audit/'probe.sha256').read_text().split()[0]
assert digest(b/'neo_32.png')==read(d/'production/classroom/neo_32.json')['png_sha256']
orig=read(b/'neo_32.json')
assert orig['runs']==3 and orig['spp']==32
def run(variant):
    assert time.time()-LOCK.stat().st_mtime < 268
    tag='rr_'+variant
    log=audit/(variant+'.log')
    img=b/(tag+'.png')
    assert not log.exists() and not img.exists()
    job={key:orig[key] for key in ('chunks','height','name','spp','ref','runs','seed','part','parts','out','profile','smooth_falloff','sun_sampling','light_sampling')}
    job['tag']=tag
    env=dict(os.environ,NB_PHYSICS_REFERENCE='0',NB_BENCH_MEASURE_LAUNCH='1',NB_BENCH_TIMEOUT_S='100',
             NB_RENDER_CORE='1',NB_ADAPTIVE='0',RAYON_NUM_THREADS='5',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',
             NB_CORE_DIAGNOSTICS='encoders')
    if job['light_sampling']!='auto':env['NB_STILL_GLOBAL_LIGHTS']=job['light_sampling']
    if variant=='early':env['NB_STILL_STAGE_PROBE']='early'
    else:assert 'NB_STILL_STAGE_PROBE' not in env
    print(time.ctime(),tag,flush=True)
    child=locked([binfile,json.dumps(job)],env=env,text=True,capture_output=True)
    log.write_text(child.stderr+'\n'+child.stdout)
    if child.returncode:
        print(child.stderr[-560:],flush=True)
        child.check_returncode()
    assert ('diagnostic stage=early' in child.stderr)==(variant=='early')
    r,=[json.loads(l[7:]) for l in child.stdout.splitlines() if l.startswith('RESULT ')]
    require_saved(from_file(d,'classroom'),orig,dict(job,**r))
    assert r['seeds']==orig['seeds']==[42,42,42] and r['denoiser']==orig['denoiser'] and r['device']=='metal'
    shutil.copy2(img,audit/(variant+'.png'))
    data=dict(job,**r,diagnostic_only=True,png_sha256=digest(img),binary_sha256=digest(binfile))
    (audit/(variant+'.json')).write_text(json.dumps(data,indent=2)+'\n')
    return data
os.nice(12)
a=run('baseline')
z=run('early')
def rgb(p):return np.array(Image.open(p).convert('RGB'),dtype=np.int16)
def diff(a,b):
    x=np.abs(rgb(a)-rgb(b))
    return dict(changed=int((x.max(-1)>0).sum()),mae=x.mean(),max=int(x.max()))
def hot(r):return {k:statistics.median(r[k][1:]) for k in ('ms','trace_ms','denoise_ms')}
report=dict(baseline=hot(a),early=hot(z),diagnostic_only=True,source=(d/'revision.txt').read_text().strip(),patch=digest(audit/'early-roulette.patch'),control=diff(b/'neo_32.png',audit/'baseline.png'),candidate=diff(audit/'baseline.png',audit/'early.png'))
(audit/'result.json').write_text(json.dumps(report,indent=2)+'\n')
print(report,flush=True)
