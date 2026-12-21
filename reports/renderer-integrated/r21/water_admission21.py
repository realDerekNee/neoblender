"""Offline check for the incoming 16a645e9 C arm. Does not launch or authorize a device job."""
from pathlib import Path
import json,sys,hashlib
r=Path(__file__).resolve().parent
sys.path.insert(0,str(Path('.integrate/rr15').resolve()))
from risk14 import WATER_SEEDS,water_guard
water=json.loads((r/'water-controls.json').read_text())
assert WATER_SEEDS==(171,353,7919)
def request(seed):
    if seed not in WATER_SEEDS:raise ValueError('seed outside the integrated set')
    return {**water['env'],'SEED':seed,'NB_WAVEFRONT':1,'NB_RENDER_CORE':0,'NB_CORE_TRACE':0,
            'NB_CORE_DIFFUSE':0,'NB_DEVICE':'gpu','NB_DENOISER':'quality','DENOISE':1,'NB_OIDN_DEVICE':'metal',
            'NB_OIDN_PREFILTER':'accurate','NB_ADAPTIVE':water['adaptive'],'NB_DEBUG':1,
            'NB_PHYSICS_REFERENCE':0,'BENCH_REQUIRE_GPU':1,'BENCH_DEVICE':'gpu','NB_BENCH_LINEAR':1,
            'NB_BENCH_STOP_ON_RESET':1}
def validate(flags,cap,seed):
    if cap!=4096 or request(seed)!=flags:raise ValueError('only the exact candidate C path')
    if flags['NB_STILL_RESERVE_FROM']>=cap:raise ValueError('adaptive extension never runs')
def receipt(text,runs):
    if runs<1 or text.count('nb: '+water['expected_debug'])!=runs:raise ValueError('no per-frame activation evidence')
    if any(k in text for k in ('CPU fallback','Metal retry','kIOGPU','GPU Hang','ImpactingInteractivity')):raise ValueError('fault')
def invalid(fn,*args):
    try:fn(*args)
    except ValueError:return 1
    raise AssertionError('accepted an invalid record')
if __name__=='__main__':
    cases=0
    for seed in WATER_SEEDS:
        flags=request(seed)
        validate(flags,4096,seed)
        cases+=invalid(water_guard,flags,4096,seed)
        for k in flags:cases+=invalid(validate,{j:v for j,v in flags.items() if j!=k},4096,seed)
        for wrong in [256,512,1024,2048,4095,4097]:cases+=invalid(validate,flags,wrong,seed)
        for k,v in [('NB_STILL_SPECIALIZE',1),('NB_STILL_RESERVE','both'),('NB_STILL_THIN',0),('NB_ADAPTIVE',0),('NB_RENDER_CORE',1),
                    ('HB_STILL_EXACT_GUIDES',1),('NB_STILL_EXACT_GUIDES',1),('NB_GUIDE_BOUNDED',0)]:
            cases+=invalid(validate,dict(flags,**{k:v}),4096,seed)
    fixture=('nb: '+water['expected_debug']+'\n')*3
    receipt(fixture,3)
    for text in ('',fixture[:-65],fixture+'CPU fallback',fixture+'Metal retry',fixture+'GPU Hang',fixture+'ImpactingInteractivity'):
        cases+=invalid(receipt,text,3)
    print('offline only:',len(WATER_SEEDS),'candidate configurations;',cases,'negative checks; zero GPU launches')
