"""Non-scoring tests. Default Rust suite unfiltered, explicit safe opt-ins in separate processes."""
import sys,os,time,signal,subprocess as sp,json
from pathlib import Path
sys.path[:0]=['bench/integrated','bench/core']
from locked import LOCK,REPORT,ROOT
import quiet
from studio_idle import Monitor
from check_only12 import tests_only
o=REPORT/'integrated/r12'
py=sys.executable
mode=sys.argv[1] if len(sys.argv)>1 else 'full'
end=544 if mode=='full' else int(mode)
owner=os.environ['INTEGRATED_LOCK_OWNER']
monitor=Monitor()
handle=LOCK.open('rb')
def left():
    assert LOCK.read_text().strip()==owner and os.path.samestat(os.fstat(handle.fileno()),LOCK.stat())
    return min(LOCK.stat().st_mtime+end,float(os.environ['INTEGRATED_STOP_AT'])-7)-time.time()
def safe():
    for _ in range(12):
        if left()<4:raise SystemExit(0)
        others=monitor.screen(tests_only(quiet.competing()))
        if not others:return
        time.sleep(0.9)
    raise SystemExit(75)
env=dict(os.environ,CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',RAYON_NUM_THREADS='4',NEOBLENDER_DAEMON='0')
def test(key,cmd,budget,**flags):
    f=o/(key+'.log')
    if f.exists() or left()<budget:return
    safe()
    if left()<budget:return
    print(time.ctime(),'verify',key,int(left()),flush=True)
    with f.open('x') as log:
        job=sp.Popen(cmd,env=dict(env,**flags),stdout=log,stderr=sp.STDOUT,start_new_session=True)
        try:
            job.wait(timeout=min(left(),max(45,budget*2)))
        except sp.TimeoutExpired:
            quiet.stop_child(job,group=True)
            print('TEST_TIMEOUT',file=log)
            raise SystemExit(76)
    print(time.ctime(),key,job.returncode,flush=True)
    raw=f.read_text(errors='replace')
    if 'kIOGPU' in raw or 'GPU Hang' in raw or job.returncode==76:raise SystemExit(76)
    if job.returncode==0:f.with_suffix('.ok').touch()
    safe()
if not (o/'physics/metal-reference.csv').exists() or not (o/'post-r7/metal-physics-needle.csv').exists():
    if left()>79:
        check=sp.run([py,'.integrate/gates12.py',str(end)])
        if check.returncode:
            log=o/'physics/metal-reference/candidate/run.log'
            text=log.read_text() if log.is_file() else ''
            if 'DISCARD {' not in text or not text.strip().endswith('None') or 'end '+owner+' 0' not in text:check.check_returncode()
            print('reference evidence rejected, no score; independent work only',flush=True)

test('workspace',['cargo','test','--release','--workspace','--offline','--no-fail-fast','-j3','--','--test-threads=1'],73)
if mode!='full' and not (o/'workspace.log').exists():raise SystemExit(0)
render='target/release/deps/neoblender_render-9c81fd1e4ee86814'
args=[render,'--ignored','--test-threads=1','--nocapture']
for name in ('volume_probe::volume_probe','cycles_directional_bsdf','terminal_light_follows_clamp_preset','emitter_in_fog_respects_transport_preset','core_simd_paired','physics_reference_tests','infinite_render_probe','dump_tex_grid','consume_forward_rays','forward_boundaries','volume_window_series','volume_branch_window','srgb_u8_table_matches_exact_encode_exhaustive','core_animation_audit'):
    args+=['--skip',name]
test('metal-correctness',args,41,NB_RENDER_CORE='1')
if len(list((o/'motion').glob('*/receipt.json')))<7 and left()>92:
    sp.run([py,'.integrate/motion12.py'],check=True)
    sp.run([py,'.integrate/score-motion12.py'],check=True)
if left()<26:raise SystemExit(0)
vol=ROOT/'target/vol12'
vol.mkdir(exist_ok=True)
scene=ROOT/'bench/volume/v3/flask.nb'
jobs=vol/'jobs.txt'
jobs.write_text(f'{scene} {vol}/probe-frame 128 42 896 476 128 128\n')
def ignored(key,case,**settings):
    test(key,[render,case,'--ignored','--nocapture','--test-threads=1'],23,**settings)
for n in range(3):
    test('switch-'+str(n),[render,'tests::gpu_matches_cpu_switching_slots_preserves_history','--exact','--nocapture'],16,NB_RENDER_CORE='1')
if (o/'workspace.log').exists() and 'tests::gpu_matches_cpu_in_a_window ... FAILED' in (o/'workspace.log').read_text():
    for tag,flags in [('fusion',dict(NB_RENDER_CORE='0',NB_WAVEFRONT='0')),('scene',dict(NB_SCENE_TRANSPORT='0.0,10.0,1.0,12,4,4,12,0,8')),('strict',dict(NB_PHYSICS_REFERENCE='1'))]:
        test('window-'+tag,[render,'tests::gpu_matches_cpu_in_a_window','--exact','--nocapture'],16,**flags)
ignored('vol-probe','volume_probe::volume_probe',NB_PHYSICS_UNCLAMPED='1',NB_RENDER_CORE='1',NB_WAVEFRONT='1',NB_ADAPTIVE='0',NB_DENOISER='quality',DENOISE='1',NB_DUMP_AOV=str(vol/'probe'),NB_VOLUME_PROBE=str(jobs))
for wf in ['0','1']:
    ignored('clear-'+wf,'infinite_render_probe',NB_RENDER_CORE=wf,NB_WAVEFRONT=wf,BENCH_DEVICE='gpu',NB_DUMP_AOV=str(vol/('clear-'+wf)))
ignored('volume-window','volume_window_series',NB_PHYSICS_UNCLAMPED='1',BENCH_DEVICE='gpu',DENOISE='0',NB_CROP_XY='896,476',NB_DUMP_AOV=str(vol/'series'),NB_EVENT_SCENE=str(scene))
# Never start clamped, control, or terminal-product fog cases. R11 strict pass only.
strict=dict(NB_PHYSICS_REFERENCE='1',NB_PHYSICS_UNCLAMPED='0',NB_CLAMP_INDIRECT='0',NB_WAVEFRONT='1',NB_RENDER_CORE='1',DENOISE='0')
ignored('fog-strict','emitter_in_fog_respects_transport_preset',NB_DUMP_AOV=str(vol/'fog'),**strict)
for device in ['0','1']:
    ignored('terminal-strict-'+device,'terminal_light_follows_clamp_preset',NB_DUMP_AOV=str(vol/('terminal'+device)),NB_FOG_TEST_METAL=device,**strict)
for t in ('test_camera_clip','test_editable_booleans'):
    test(t,['/Applications/Blender.app/Contents/MacOS/Blender','-b','--factory-startup','-Y','--python-exit-code','1','-P','neoblender_bridge/'+t+'.py'],15)
test('python-final',['/bin/zsh','.integrate/pytest12.sh'],62)
test('cli-roundtrip',['/bin/zsh','.integrate/local-ci12.sh'],58)
test('bvh-timing',[render,'--ignored','core_simd_paired','--nocapture'],28)
glb=ROOT/'target/ci-check12/three-scene.glb'
if glb.exists():
    test('wasm-timing',['target/release/deps/neoblender_wasm-31891a64382aa7f4','--ignored','prepare_time_of_a_real_scene','--nocapture'],28,NB_TIME_GLB=str(glb))
