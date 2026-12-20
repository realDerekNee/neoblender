"""Nonbenchmark regression checks, only under an exclusive, published PID and flock."""
from pathlib import Path
import os, subprocess as sp, sys, time, traceback
sys.path[:0]=['bench/integrated','bench/core']
import quiet,physical
from studio_idle import Monitor
from check_only8 import tests_only
sys.path.insert(0,str(physical.PKG))
import score
os.chdir(physical.ROOT)
score.work=physical.WORK
folder=physical.REPORT/'integrated/r8'
env=dict(os.environ,CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='8',RAYON_NUM_THREADS='4',NEOBLENDER_DAEMON='0')
def verify(holder):
    def check():
        assert os.path.samestat(os.fstat(holder.fileno()), quiet.LOCK.stat())
        assert quiet.LOCK.read_text().strip() == os.environ["INTEGRATED_LOCK_OWNER"]
        for i in range(11):
            busy=tests_only(Monitor().screen(quiet.competing()))
            if not busy: break
            print("non-timed check paused",busy,flush=True)
            time.sleep(1)
        assert not busy
        assert time.time()-quiet.LOCK.stat().st_mtime < 565
    def run(command,flag,log):
        check()
        with (folder/log).open('a') as f:
            job=sp.run(command,stdout=f,stderr=sp.STDOUT,env=dict(env,**flag),timeout=min(180,560-time.time()+quiet.LOCK.stat().st_mtime))
        check()
        print(command[-1],job.returncode,flush=True)
    run(['cargo','test','--release','--workspace','--offline','--no-fail-fast','-j','3','--','--test-threads=1'],{},'workspace.log')
    base=['cargo','test','--offline','--release','-p','neoblender-render','--lib']
    for index in range(3):
        run([*base,'tests::gpu_matches_cpu_switching_slots_preserves_history','--','--exact','--test-threads=1'],{},f'switch-{index}.log')
    args=[*base,'--','--ignored','--test-threads=1']
    for name in ('cycles_directional_bsdf','terminal_light_follows_clamp_preset','emitter_in_fog_respects_transport_preset','core_simd_paired','physics_reference_tests','infinite_render_probe','dump_tex_grid','consume_forward_rays','forward_boundaries','volume_window_series','srgb_u8_table_matches_exact_encode_exhaustive'):
        args+=['--skip',name]
    run(args,{'NB_RENDER_CORE':'1'},'metal-correctness.log')
    for wf in ['0','1']:
        run([*base,'infinite_render_probe','--','--ignored','--nocapture'],dict(NB_RENDER_CORE=wf,NB_WAVEFRONT=wf,BENCH_DEVICE='gpu',NB_DUMP_AOV=str(Path('target/vol8/clear-'+wf).resolve())),'metal-correctness.log')
    run([*base,'volume_window_series','--','--ignored','--nocapture'],dict(BENCH_DEVICE='gpu',DENOISE='0',NB_CROP_XY='896,476',NB_DUMP_AOV=str(Path('target/vol8/series').resolve()),NB_EVENT_SCENE=str(Path('bench/volume/v3/flask.nb').resolve())),'metal-correctness.log')
    for mode,(ref,uncapped,wf) in {'physics':('1','0','1'),'control':('0','1','1'),'product':('0','0','1'),'capped':('0','0','1'),'fused':('1','0','0')}.items():
        run([*base,'emitter_in_fog_respects_transport_preset','--','--ignored','--nocapture','--test-threads=1'],dict(NB_CLAMP_INDIRECT=str(int(mode=='capped')),NB_DUMP_AOV=str(Path('target/vol8/'+mode).resolve()),NB_PHYSICS_REFERENCE=ref,NB_PHYSICS_UNCLAMPED=uncapped,NB_WAVEFRONT=wf,NB_RENDER_CORE=wf,DENOISE='0'),'fog-'+mode+'.log')
        for metal in ('0','1'):
            label='terminal-'+mode+'-'+metal
            run([*base,'terminal_light_follows_clamp_preset','--','--ignored','--nocapture','--test-threads=1'],dict(NB_CLAMP_INDIRECT=str(int(mode=='capped')),NB_DUMP_AOV=str(Path('target/vol8/'+label).resolve()),NB_PHYSICS_REFERENCE=ref,NB_PHYSICS_UNCLAMPED=uncapped,NB_WAVEFRONT=wf,NB_RENDER_CORE=wf,DENOISE='0',NB_FOG_TEST_METAL=metal),label+'.log')
    check()
    for case in ('test_camera_clip','test_editable_booleans'):
        run(['/Applications/Blender.app/Contents/MacOS/Blender','-b','--factory-startup','-Y','--python-exit-code','1','-P','neoblender_bridge/'+case+'.py'],{},'bridge.log')
    check()

with quiet.LOCK.open('rb') as h:
    verify(h)
    assert time.time() - quiet.LOCK.stat().st_mtime < 466
    sp.run(['target/release/deps/neoblender_cli-46b5f997683a90da','--ignored','live_download_of_a_small_public_file'],stdout=(folder/'network-test.log').open('w'),stderr=sp.STDOUT,timeout=22)
    if not Path("/tmp/hb_tex_grid.json").exists():
        sp.run(['target/release/deps/neoblender_render-9c81fd1e4ee86814','--ignored','dump_tex_grid'],stdout=(folder/'dump.log').open('w'),timeout=10,check=True)
        Path("/tmp/hb_tex_grid.json").rename('.integrate/hb_tex_grid-r8.json')
    sp.run(['target/release/deps/neoblender_render-9c81fd1e4ee86814','--ignored','srgb_u8_table_matches_exact_encode_exhaustive'],stdout=(folder/'color.log').open('w'),timeout=15,check=True)
    sp.run(['/bin/zsh','-e','.integrate/cpu-extra8.sh'],stdout=(folder/'cpu-extra.log').open('w'),stderr=sp.STDOUT,timeout=40,check=True)
    assert time.time() - quiet.LOCK.stat().st_mtime < 508
    sp.run(['/bin/zsh','.integrate/pytest8.sh'],env=dict(env,PYTHONDONTWRITEBYTECODE='1'),stdout=(folder/'python-final.log').open('w'),stderr=sp.STDOUT,timeout=48,check=True)
