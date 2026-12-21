"""Single-use synthetic R2 emitter command test, never a product or an official time."""
from common18 import *
import re,math,array
label,_,tag=sys.argv[1:]
out=start(label)
bin=bind(tag,'gpu_bench')
assert tag=='candidate' and (w/'current').read_text().strip()==l.head
sys.path.insert(0,str(w/'src/bench/core'))
from emitter_smoke import fixture,check_commands,W,H,CAP,SEED
assert (W,H,CAP,SEED)==(131,83,80,9029)
grid=out/'emitter_grid.nb'
grid.write_text(fixture())
results=[]
for minimum in (16,32):
    for paced in (0,1):
        dense=None
        for compact in (0,1):
            assert l.timeleft()>40
            stage=out/f'm{minimum}-paced{paced}-compact{compact}'
            opts=dict(NB_DEVICE='gpu',BENCH_DEVICE='gpu',BENCH_REQUIRE_GPU=1,NB_BENCH_STOP_ON_RESET=1,
                      NB_DEBUG=1,MTL_DEBUG_LAYER=1,NB_CORE_DIAGNOSTICS='encoders',SEED=SEED,
                      NB_CORE_PACED=paced,NB_CORE_TRACE_PATHS=65536,NB_RENDER_CORE=0,NB_CORE_TRACE=0,
                      NB_CORE_PACK=compact,NB_STILL_EMITTER_COVERAGE=1,NB_WAVEFRONT=1,
                      NB_ADAPTIVE=.12,NB_ADAPTIVE_MIN=minimum,NB_DENOISER='quality',
                      NB_OIDN_DEVICE='metal',NB_BENCH_LINEAR=1,DENOISE=1)
            res=l.launch(stage,[bin,'still',grid,W,H,CAP,1,stage],opts)
            log=res.stdout+'\n'+res.stderr
            assert 'Metal API Validation Enabled' in log and 'tracking camera-visible emitters' in log
            assert 'wavefront per-stage encoder diagnostics' in log and 'oidn-quality-metal' in log
            assert not re.search(r'Metal retry|kIOGPU|GPU Hang|CPU fallback|MTLCommandBufferError|MTLDebug.*error',log,re.I)
            commands,maximum,active=check_commands(log,compact,minimum+16)
            raw,=stage.glob('*.f32')
            v=array.array('f',raw.read_bytes())
            assert len(v)==W*H*3 and all(map(math.isfinite,v)) and max(v)>0
            digest=l.digest(raw)
            if compact:assert dense==(digest,active)
            else:dense=(digest,active)
            results.append(dict(name=stage.name,tree=l.head,owner=l.owner,commands=commands,max_paths=maximum,active=active,digest=digest))
            retire(raw)
            l.write(results,out/'grid.json')
assert len(results)==8 and l.eligibility()
