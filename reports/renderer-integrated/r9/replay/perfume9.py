"""One ticket, one product. Complete the first recipe including linear replay before the expensive fixed group."""
import time,os,sys,subprocess as sp
sys.path.insert(0,'bench/integrated')
import stills
from locked import LOCK,REPORT
assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
name='perfume_glass'
base=REPORT/'integrated/r9/stills'
def energy():
    sp.run([sys.executable,'bench/integrated/energy.py','r9',name],check=True)
stills.prepare_reference(base,name)
stills.cycles(base,name)
for seed in stills.SEEDS:
    stills.neo(base,name,seed)
energy()
age=time.time()-LOCK.stat().st_mtime
if age<246 and time.time()+94 < float(os.environ['INTEGRATED_STOP_AT']):
    stills.fixed_product(base,name,512)
    energy()
else:
    print('fixed group outstanding due to session window',age,flush=True)
