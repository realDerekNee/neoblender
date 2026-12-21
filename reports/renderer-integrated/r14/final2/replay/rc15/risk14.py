"""Stop the archived R8 and R168 configurations at dispatch, independent of the scene name."""
from pathlib import Path
import json
def project_guard(bin_dir,args,flags):
    binary=Path(args[0])
    if binary.name not in ('production','instanced'):
        raise ValueError('only the two installed project renderers are allowed')
    if binary.resolve()!=(Path(bin_dir)/binary.name).resolve():raise ValueError('non-release project renderer')
    if any(k.startswith(('NB_TRIAL_', 'NB_CORE_PACED','NB_CORE_COMPARE','NB_CORE_BANDS','NB_CORE_STRIPE')) for k in flags):
        raise ValueError('experimental submission or comparison mode')
    if str(flags.get('NB_BENCH_STOP_ON_RESET'))!='1':raise ValueError('GPU reset must stop the draw')
    if binary.name=='production':
        q=json.loads(args[-1])
        if q['profile']!='scene' or (q['spp'],q['seed'],q['runs'],q['height']) not in [(n,17431,3,1080) for n in (12,32)]:
            raise ValueError('retired prepared project setup')
        if str(flags.get('NB_RENDER_CORE'))!='0' or str(flags.get('NB_CORE_TRACE'))!='0':
            raise ValueError('explicit prepared core is excluded')
    elif list(map(str,args[2:]))!=['12','17431','3','trial']:
        raise ValueError('retired instance dispatch')

WATER_SEEDS=(171,353,7919)

def water_guard(flags,cap,seed):
    if cap!=256 or seed not in WATER_SEEDS or str(flags.get('SEED'))!=str(seed):
        raise ValueError('retired high-spp caustic request or seed')
    if any('CAUSTICS' in key for key in flags):
        raise ValueError('experimental caustic kernels are not eligible')
    for k,v in {'NB_RENDER_CORE':'0','NB_CORE_TRACE':'0','NB_WAVEFRONT':'1','NB_ADAPTIVE':'0.005',
                'NB_CORE_DIFFUSE':'0','NB_OIDN_DEVICE':'metal','DENOISE':'1','NB_OIDN_PREFILTER':'accurate'}.items():
        if str(flags.get(k))!=v:raise ValueError('wrong wavefront path: '+k)

def glass_guard(scene,cap):
    if scene=='perfume_glass' and cap not in (240,320,512):
        raise ValueError('retired perfume tier')
