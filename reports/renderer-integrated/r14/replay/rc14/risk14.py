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
    elif list(map(str,args[2:])) not in [[str(n),'17431','3','trial'] for n in (12,32)]:
        raise ValueError('retired instance dispatch')
