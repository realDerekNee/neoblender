"""Nonbenchmark regression checks, only under an exclusive, published PID and flock."""
from pathlib import Path
import os, subprocess as sp, sys, time, traceback
sys.path[:0]=['bench/integrated','bench/core']
import quiet,physical
from studio_idle import Monitor
from check_only9 import tests_only
sys.path.insert(0,str(physical.PKG))
import score
os.chdir(physical.ROOT)
score.work=physical.WORK
folder=physical.REPORT/'integrated/r11/post-r7'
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
        assert time.time()-quiet.LOCK.stat().st_mtime < 530
        assert time.time()<float(env["INTEGRATED_STOP_AT"])-21
    def run(command,flag,log):
        check()
        with (folder/log).open('a') as f:
            job=sp.run(command,stdout=f,stderr=sp.STDOUT,env=dict(env,**flag),timeout=min(180,550-time.time()+quiet.LOCK.stat().st_mtime,float(env["INTEGRATED_STOP_AT"])-time.time()-5))
        check()
        print(command[-1],job.returncode,flush=True)
    base=['cargo','test','--offline','--release','-p','neoblender-render','--lib']
    # Keep the original unfiltered result. Re-run the complete library after
    # the analytic R7 fixture correction, without disabling any assertions.
    run([*base,'--','--test-threads=1'],{},'library-recheck.log')
    if 'test tests::gpu_matches_cpu_in_a_window ... FAILED' in (folder/'library-recheck.log').read_text():
        for mode,flags in [('wavefront',{'NB_RENDER_CORE':'1','NB_WAVEFRONT':'1'}),('fused',{'NB_RENDER_CORE':'0','NB_WAVEFRONT':'0'})]:
            run([*base,'tests::gpu_matches_cpu_in_a_window','--','--exact','--nocapture'],flags,'window-'+mode+'.log')
    args=[*base,'--','--ignored','--test-threads=1','--nocapture']
    for name in ('volume_probe::volume_probe','cycles_directional_bsdf','terminal_light_follows_clamp_preset','emitter_in_fog_respects_transport_preset','core_simd_paired','physics_reference_tests','infinite_render_probe','dump_tex_grid','consume_forward_rays','forward_boundaries','volume_window_series','volume_branch_window','srgb_u8_table_matches_exact_encode_exhaustive'):
        args+=['--skip',name]
    run(args,{'NB_RENDER_CORE':'1','NB_CORE_AUDIT_DIR':str(folder/'anim'/'native')},'metal-correctness.log')
    run([*base,'volume_probe::volume_probe','--','--ignored','--nocapture','--test-threads=1'],
        dict(NB_PHYSICS_UNCLAMPED='1',NB_RENDER_CORE='1',NB_WAVEFRONT='1',NB_ADAPTIVE='0',NB_DENOISER='quality',DENOISE='1',
             NB_DUMP_AOV=str(Path('target/vol11/probe').resolve()),NB_VOLUME_PROBE=str(Path('target/vol11/jobs.txt').resolve())),'vol-probe.log')
    for wf in ['0','1']:
        run([*base,'infinite_render_probe','--','--ignored','--nocapture'],dict(NB_RENDER_CORE=wf,NB_WAVEFRONT=wf,BENCH_DEVICE='gpu',NB_DUMP_AOV=str(Path('target/vol11/clear-'+wf).resolve())),'metal-correctness.log')
    run([*base,'volume_window_series','--','--ignored','--nocapture'],dict(NB_PHYSICS_UNCLAMPED='1',BENCH_DEVICE='gpu',DENOISE='0',NB_CROP_XY='896,476',NB_DUMP_AOV=str(Path('target/vol11/series').resolve()),NB_EVENT_SCENE=str(Path('bench/volume/v3/flask.nb').resolve())),'metal-correctness.log')
    for mode,(ref,uncapped,wf) in {'physics':('1','0','1'),'control':('0','1','1'),'product':('0','0','1'),'fused':('1','0','0')}.items():
        if mode!='product':run([*base,'emitter_in_fog_respects_transport_preset','--','--ignored','--nocapture','--test-threads=1'],dict(NB_CLAMP_INDIRECT='0',NB_DUMP_AOV=str(Path('target/vol11/'+mode).resolve()),NB_PHYSICS_REFERENCE=ref,NB_PHYSICS_UNCLAMPED=uncapped,NB_WAVEFRONT=wf,NB_RENDER_CORE=wf,DENOISE='0'),'fog-'+mode+'.log')
        for metal in ('0','1'):
            label='terminal-'+mode+'-'+metal
            run([*base,'terminal_light_follows_clamp_preset','--','--ignored','--nocapture','--test-threads=1'],dict(NB_CLAMP_INDIRECT='0',NB_DUMP_AOV=str(Path('target/vol11/'+label).resolve()),NB_PHYSICS_REFERENCE=ref,NB_PHYSICS_UNCLAMPED=uncapped,NB_WAVEFRONT=wf,NB_RENDER_CORE=wf,DENOISE='0',NB_FOG_TEST_METAL=metal),label+'.log')
    check()
    for case in ('test_camera_clip','test_editable_booleans'):
        run(['/Applications/Blender.app/Contents/MacOS/Blender','-b','--factory-startup','-Y','--python-exit-code','1','-P','neoblender_bridge/'+case+'.py'],{},'bridge.log')
    check()

with quiet.LOCK.open('rb') as h:
    verify(h)
    assert time.time() - quiet.LOCK.stat().st_mtime < 466
    assert time.time() - quiet.LOCK.stat().st_mtime < 508
    sp.run(['/bin/zsh','.integrate/pytest7-11.sh'],env=dict(env,PYTHONDONTWRITEBYTECODE='1'),stdout=(folder/'python-final.log').open('w'),stderr=sp.STDOUT,timeout=48,check=True)
