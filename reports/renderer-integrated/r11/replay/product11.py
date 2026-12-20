"""One ticket for the independent 8192-spp reference, both timings and three linear replays."""
import json,os,sys,subprocess as sp,time
from pathlib import Path
sys.path.insert(0,'bench/integrated')
from locked import REPORT, LOCK
import stills as st
name=sys.argv[1]
o=REPORT/'integrated/r11'
caps={'perfume_glass':640,'phone_dark':384,'speaker_light':192}
assert name in caps
# Quality mode without the optional packed, selective or balanced guide policy.
st.FLAGS.pop("NB_CORE_AUX",None)
st.CORE.pop("NB_CORE_GLASS_AUX",None)
st.CORE.update(NB_OIDN_PREFILTER="accurate")
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(float(os.environ['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+550)-time.time()
def call(*args):
    print(time.ctime(),int(left()),*args)
    sp.run([sys.executable,*args],check=True)
if not (o/'references'/name/'receipt.json').exists():
    if left()<180:raise SystemExit(74)
    call('.integrate/reference11.py',name)
base=o/'stills'
ref=st.reference(base,name)
if left()<45:raise SystemExit(74)
st.cycles(base,name)
for seed in st.SEEDS:
    cap=caps[name]
    key=f'fixed{cap}'
    folder=base/f'{name}-{key}-{seed}'
    print(time.ctime(),int(left()),name,key,seed)
    if left()<105:raise SystemExit(74)
    if not (folder/'result.json').exists():
        assert not folder.exists()
    st.neo(base,name,seed,key,cap,{'NB_CORE_FOCUS':0,'NB_CORE_REFINE':0,'NB_CORE_SURROUND':0,'NB_ADAPTIVE':0,'NB_CORE_ROI':0})
    if left()<39:raise SystemExit(74)
    call('.integrate/energy11.py','r11',name)
call('bench/integrated/measure.py','r11','product')
