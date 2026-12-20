"""One queued, non-scoring post-port validation batch. Waiting does not consume the lease."""
import os,sys,json,time,subprocess as sp
from pathlib import Path
sys.path[:0]=['bench/integrated','bench/core']
from locked import LOCK,REPORT,ROOT
import quiet
from studio_idle import Monitor
from check_only9 import tests_only
z=REPORT/'integrated/r11/post-r7'
settings=dict(os.environ,NEOBLENDER_DAEMON='0',CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',RAYON_NUM_THREADS='4')
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(LOCK.stat().st_mtime+543,float(os.environ['INTEGRATED_STOP_AT'])-9)-time.time()
def check():
    for i in range(12):
        busy=tests_only(Monitor().screen(quiet.competing()))
        if not busy:return
        time.sleep(1)
    print('disallow competition',busy,flush=True)
    raise SystemExit(75)
def run(label,args,reserve,**kw):
    f=z/(label+'.log')
    if f.exists():return
    if left()<reserve:print('defer',label,flush=True);return
    check()
    if left()<reserve:return
    print(time.ctime(),int(left()),label,flush=True)
    with f.open('x') as log:
        r=sp.run(args,stdout=log,stderr=sp.STDOUT,env=dict(settings,**kw),timeout=min(left(),400))
    print(time.ctime(),int(left()),label,'exit',r.returncode,flush=True)
    if 'kIOGPU' in f.read_text(errors='replace') or r.returncode==76:raise SystemExit(76)
    if r.returncode==0:f.with_suffix('.ok').touch()
    check()
assert (z/'ready').exists()
assert (z/'revision.txt').read_text().strip()==sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
for f in ['executables.sha256','probes.sha256','../executables.sha256']:
    sp.run(['shasum','-a256','-c',z/f],check=True,stdout=sp.DEVNULL)
py=sys.executable
sp.run([py,'.integrate/pre8.py'],check=True)
run('metal',[py,'.integrate/r7gate11.py','metal'],43)
if not (z/'metal.ok').exists():
    diagnostic=' '.join(p.read_text(errors='replace') for p in z.glob('metal-*/integrated11/run.log'))
    if any(x in diagnostic for x in ('kIOGPU','GPU Hang','DISCARD lost','DISCARD expired')):raise SystemExit(76)
    print('metal validation incomplete, preserve raw output',flush=True)
run('workspace',['cargo','test','--release','--workspace','--offline','--no-fail-fast','-j','3','--','--test-threads=1'],59)
# R11 had Metal errors above the 32 spp Classroom diagnostic. Keep the R7 check at 32.
run('high',[py,'.integrate/smoke7-11.py','monster','perfume-365','perfume-2027','perfume-7919'],35)
run('low',[py,'.integrate/smoke7-11.py','phone_dark','speaker_light','film','water','volume'],27)
run('anim-check',[py,'.integrate/anim7-11.py'],48)
run('classroom',[py,'.integrate/smoke7-11.py','classroom'],42)
if left()>93 and (not (z.parent/'cloth/full.log').exists() or (z.parent/'cloth/results.csv').exists()):
    run('cloth-full',[py,'.integrate/clothfull11.py','r7'],85)
if left()>45:run('paired',[py,'.integrate/smoke7-11.py','check-phone_dark','check-speaker_light','check-water','check-film'],44)
if left()>137 and not (z.parent/'metal-correctness.log').exists():
    run('extra-r7',[py,'.integrate/verify7-11.py'],121)
render='target/release/deps/neoblender_render-9c81fd1e4ee86814'
if left()>70:
    run('six-metal',[render,'--ignored','--test-threads=1','--nocapture','guided_slab_conserves_rgb','sharp_glass_does_not_enable_volume_history','prepared_textures_survive_eviction_and_clip_only_primary_rays','core_animation_audit'],60,NB_RENDER_CORE='1',NB_CORE_AUDIT_DIR=str(z/'anim/six'))
for i in range(3):
    if left()>22:run('switch-'+str(i),[render,'tests::gpu_matches_cpu_switching_slots_preserves_history','--exact','--test-threads=1','--nocapture'],20)
if left()>73:
    run('local-ci',['/bin/zsh','.integrate/local-ci7-11.sh'],36)
if left()>63:
    locked=[py,'bench/integrated/locked.py','--batch-child',os.environ['INTEGRATED_LOCK_OWNER']]
    run('bvh-timing',[*locked,render,'--ignored','core_simd_paired','--nocapture'],32)
    wasm='target/release/deps/neoblender_wasm-31891a64382aa7f4'
    if (z/'local-ci.ok').exists():
        run('wasm-timing',[*locked,wasm,'--ignored','prepare_time_of_a_real_scene','--nocapture'],28,NB_TIME_GLB=str(Path('target/ci-check7-11/three-scene.glb').resolve()))
print(time.ctime(),'remaining',int(left()))
