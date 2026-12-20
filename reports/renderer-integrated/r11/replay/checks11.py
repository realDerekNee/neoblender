from pathlib import Path
import os,sys,time,subprocess as sp
sys.path[:0]=['bench/integrated','bench/core']
from locked import REPORT,LOCK
import quiet
from studio_idle import Monitor
from check_only9 import tests_only
f=REPORT/'integrated/r11'
env=dict(os.environ,CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',RAYON_NUM_THREADS='4')
owner=env['INTEGRATED_LOCK_OWNER']
render='target/release/deps/neoblender_render-9c81fd1e4ee86814'
wasm='target/release/deps/neoblender_wasm-31891a64382aa7f4'
def check():
    assert LOCK.read_text().strip()==owner
    for i in range(13):
        busy=tests_only(Monitor().screen(quiet.competing()))
        if not busy:break
        print(time.ctime(),busy);time.sleep(1)
    assert not busy,busy
    return min(float(env['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+550)-time.time()
def run(name,cmd,limit=90,**kw):
    sec=check()
    p=f/(name+'.log')
    if p.exists(): return  # preserve the first result, including a failure
    if sec<limit: print("defer",name,flush=True);return
    print(time.ctime(),name,flush=True)
    with p.open('a') as log:
        ret=sp.run(cmd,stdout=log,stderr=sp.STDOUT,timeout=limit,env=dict(env,**kw)).returncode
    check()
    print(name,ret,time.ctime(),flush=True)
    if not ret: (f/(name+'.ok')).touch()
locked=[sys.executable,'bench/integrated/locked.py','--batch-child',owner]
run('workspace',['cargo','test','--release','--workspace','--offline','--no-fail-fast','-j','3','--','--test-threads=1'],95)
if not (f/'cpu-pre.log').exists():
    run('cpu-pre',['/bin/zsh','.integrate/cpu-extra11.sh'],70)
    run('directional',[render,'cycles_directional_bsdf','--ignored','--nocapture'],10,NB_CYCLES_BSDF='1',NB_PHYSICS_REFERENCE='1')
switch='tests::gpu_matches_cpu_switching_slots_preserves_history'
for j in range(3):
    run('switch-'+str(j),[render,switch,'--exact','--test-threads=1','--nocapture'],45)
run('six-metal',[render,'--ignored','--test-threads=1','--nocapture','guided_slab_conserves_rgb','sharp_glass_does_not_enable_volume_history','prepared_textures_survive_eviction_and_clip_only_primary_rays','core_animation_audit'],65,NB_RENDER_CORE='1',NB_CORE_AUDIT_DIR=str(f/'anim/six'))
if not (f/'local-ci.log').exists():
    run('local-ci',['/bin/zsh','.integrate/local-ci11.sh'],32)
if check()>105 and (not (f/'bvh-timing.ok').exists() or not (f/'wasm-timing.ok').exists()):
    if not sp.run([sys.executable,'.integrate/pre8.py']).returncode:
        run('bvh-timing',[*locked,render,'--ignored','core_simd_paired','--nocapture'],60)
        run('wasm-timing',[*locked,wasm,'--ignored','prepare_time_of_a_real_scene','--nocapture'],60,NB_TIME_GLB=str(Path('target/ci-check11/three-scene.glb').resolve()))
