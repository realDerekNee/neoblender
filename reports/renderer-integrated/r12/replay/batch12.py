from pathlib import Path
import os,sys,json,time,subprocess as sp,shutil
sys.path.insert(0,'bench/integrated')
from locked import LOCK,REPORT,ROOT,locked
from stills import digest
o=REPORT/'integrated/r12'
import pidwatch12
py=sys.executable
label=sys.argv[1]
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(float(os.environ['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+552)-time.time()
def call(*cmd,limit=30,env=None):
    if left()<limit:
        print('defer',cmd,flush=True);raise SystemExit(74)
    print(time.ctime(),round(left()),'starting',*cmd,flush=True)
    sp.run([py,*cmd],env=env,check=True)
def after():
    if left()>20:
        sp.run(['shasum','-a256','-c',o/'executables.sha256'],check=True,stdout=sp.DEVNULL)
    print(time.ctime(),'remaining',left())
assert (o/'ready').is_file()
sp.run(['shasum','-a256','-c',o/'probes.sha256'],check=True,stdout=sp.DEVNULL)
if label=='speaker-clean':
    call('.integrate/product12.py','speaker_light',limit=165)
    call('.integrate/gates12.py','370',limit=12)
    if left()>225:call('.integrate/qa12.py','377',limit=86)
elif label in ('water','water-fresh'):
    if not (o/'physics/metal-reference.csv').exists() or not (o/'post-r7/metal-physics-needle.csv').exists():
        call('.integrate/gates12.py','380',limit=85)
    import stills as st
    st.BIN=ROOT/'target/intbin12/gpu_bench'
    st.WATER.pop('NB_CORE_AUX',None)
    st.WATER['NB_OIDN_PREFILTER']='accurate'
    if not (o/'reference/water/receipt.json').exists():call('.integrate/water12.py',limit=162)
    if left()<130:raise SystemExit(74)
    # The upstream driver also puts the seed into its transport receipt
    # before selecting the timed draw. Initialize that receipt to the actual
    # draw (42); the independent EXR reference keeps 117.
    assert json.loads((o/'reference/water/combine.json').read_text())['seed']==117
    os.environ['CAUSTICS_REFERENCE_SEED']='42'
    st.main('r12',['water-cycles'])
    del os.environ['CAUSTICS_REFERENCE_SEED']
    cy=json.loads((o/'stills/water-cycles/result.json').read_text())['row']
    assert cy['seed']==cy['transport']['seed']==42 and cy['spp']==8192
    for seed in (42,171,353):
        if left()<79:raise SystemExit(74)
        st.neo(o/'stills','water',seed,'cascade',3072)
        call('.integrate/energy12.py','r12','water')
    call('bench/integrated/measure.py','r12','water',limit=9)
    if left()>258 and not (o/'motion/source-r11').exists():
        call('.integrate/motion12.py',limit=108)
        call('.integrate/score-motion12.py',limit=5)
    if left()>213:call('.integrate/qa12.py','372',limit=90)
elif label in ('classroom','monster','monster-clean'):
    call('.integrate/realbatch12.py',label.split('-')[0],limit=250)
elif label in ('volume','volref'):
    call('.integrate/volbatch12.py',label,limit=130)
elif label=='qa':
    call('.integrate/qa12.py',limit=125)
elif label.startswith('film'):
    call('.integrate/filmbatch12.py',label,limit=82)
elif label in ('hops','speed','motion'):
    if label=='motion':
        call('.integrate/motion12.py',limit=99)
        call('.integrate/score-motion12.py',limit=5)
    else: call('.integrate/runhops12.py',label)
else:raise ValueError(label)
after()
