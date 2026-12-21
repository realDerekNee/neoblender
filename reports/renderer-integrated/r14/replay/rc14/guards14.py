"""Offline check of quarantined requests against the frozen acquisition policy. No launches."""
import json,re,sys
from pathlib import Path
import lane13 as l
from risk14 import project_guard,glass_guard,water_guard,WATER_SEEDS
from delivery_large13 import primary_cap,extra_caps,source
z=l.o
def denied(fn,*args):
    try:fn(*args)
    except ValueError:return True
    raise AssertionError('retired command unexpectedly admitted')
s=l.read(z/'audit/spring-request.json')
control=l.read(z/'audit/spring-control.json')
src,entry=source(l,'spring')
assert control['src']==entry['sha256']==l.digest(src) and s['binary']==l.digest(l.binary.parent/'instanced')
assert (control['w'],control['h'],control['frame'])==(2164,1080,5)
cmd=[l.binary.parent/'instanced',*s['command'][1:]]
flags=dict(s['flags'],NB_BENCH_STOP_ON_RESET=1)
assert cmd[-4:]==['32','17431','3','trial']
denied(project_guard,l.binary.parent,cmd,flags)
project_guard(l.binary.parent,cmd[:2]+[12,17431,3,'trial'],flags)
for k in (True,False):
    assert primary_cap('instanced',True)==12 and extra_caps(True,k,'instanced')==()
    assert primary_cap('production',True)==32 and extra_caps(True,k,'production')==(() if k else (12,))
w=l.read(z/'audit/water-request.json');p=l.read(z/'audit/perfume-request.json')
assert w['binary']!=l.digest(l.binary)!=p['binary']
assert '3072' in w['command'] and '160' in p['command']
denied(water_guard,w['flags'],3072,42)
denied(glass_guard,'perfume_glass',160)
assert 42 not in WATER_SEEDS
recipes=l.read(z/'recipes.json')
for q in recipes['perfume_glass']:glass_guard('perfume_glass',q[0])
for file in ['spring','water','perfume']:
    assert 'GPU Hang' in (z/f'audit/{file}-hang.log').read_text()
print(json.dumps(dict(offline_only=True,source_sha=control['src'],instanced_sha=s['binary'],retired_32=True,
                active_caps=dict(instanced=[12],production=[32,12]),holdout_caps=dict(instanced=[12],production=[32]),
                cycles_cap=32,explicit_phone=False,water_seeds=WATER_SEEDS,water_cap=256,
                water_experimental=False,perfume=recipes['perfume_glass']),indent=2))
