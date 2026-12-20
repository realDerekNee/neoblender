"""Prespecified R10 combinations. Record actual profiles, never assume a requested switch took effect."""
from pathlib import Path
import os,sys,json,subprocess as sp,time
sys.path.insert(0,'bench/integrated')
import stills
from locked import LOCK,REPORT
assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
name=sys.argv[1]
assert name in stills.SCENES
o=REPORT/'integrated/r10'
base=o/'stills'
def energy():sp.run([sys.executable,'bench/integrated/energy.py','r10',name],check=True)
def room(seconds):return time.time()-LOCK.stat().st_mtime < 335-seconds and time.time()+seconds < float(os.environ['INTEGRATED_STOP_AT'])
stills.prepare_reference(base,name)
stills.cycles(base,name)
if name=='speaker_light':
    for seed in stills.SEEDS:stills.neo(base,name,seed,'paced64',64,dict(NB_CORE_PACED=1,NB_ADAPTIVE=0.05,NB_CORE_FOCUS=0,NB_CORE_REFINE=0,NB_CORE_SURROUND=0))
    energy()
    sys.exit()
for seed in stills.SEEDS:stills.neo(base,name,seed)
energy()
if name=='perfume_glass' and room(91):
    stills.fixed_product(base,name,512)
    energy()
for recipe in (['core102','core94'] if name=='phone_dark' else ['core94']):
    if not room(43):break
    item,=[r for r in json.loads((o/(recipe+'.json')).read_text())['selected'] if r['role']=='primary' and r['scene']==name]
    assert item['spp']==(128 if recipe=='core102' else 96) and item['height']==720
    env={k:v for k,v in item['environment'].items() if k.startswith('NB_CORE_') or k in ('NB_ADAPTIVE','NB_ADAPTIVE_MIN','NB_GLASS_RESOLVE','RAYON_NUM_THREADS')}
    # Remove legacy recipe priorities when invoking the core scheduler.
    before=stills.CORE
    stills.CORE={}
    try:
        for seed in stills.SEEDS:stills.neo(base,name,seed,'r'+recipe[4:]+'scene',item['spp'],env)
    finally:stills.CORE=before
    energy()
if name=='phone_dark' and room(64):
    stills.fixed_product(base,name,256)
    energy()
