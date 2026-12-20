"""One reference and measured pairs per lease. No retry after launch or Metal failure."""
import sys,time,os,subprocess as sp,json,csv
from pathlib import Path
sys.path[:0]=['bench/integrated','bench/core']
from locked import LOCK,REPORT,ROOT
import quiet
from studio_idle import Monitor
o=REPORT/'integrated/r12'
py=sys.executable
s=sys.argv[1]
assert s in ('monster','classroom')
b=ROOT/'target/production'/s/'int12'
owner=os.environ['INTEGRATED_LOCK_OWNER']
watch=Monitor()
def left():
    assert LOCK.read_text().strip()==owner
    return min(float(os.environ['INTEGRATED_STOP_AT'])-7,LOCK.stat().st_mtime+551)-time.time()
def screen(phase):
    for _ in range(14):
        raw=quiet.competing()
        active=watch.screen(raw)
        lines=sp.check_output(['ps','-ax','-o','pid,ppid,etime,comm'],text=True)
        with (o/'monitor'/(s+'-'+owner+'.jsonl')).open('a') as f:
            print(json.dumps(dict(date=time.ctime(),phase=phase,age=time.time()-LOCK.stat().st_mtime,owner=owner,processes=raw,unverified=active,studio=watch.previous,blender=[l.strip() for l in lines.splitlines() if 'Blender.app/Contents/MacOS/Blender' in l])),file=f)
        if not active:return
        time.sleep(1)
    raise SystemExit(75)
def run(*args,limit=12,guard=True):
    if guard: screen(str(args))
    print(time.ctime(),int(left()),args,flush=True)
    if left()<limit:raise SystemExit(74)
    sp.run([py,*args],check=True)
def scores():
    run('bench/integrated/measure.py','r12','production',guard=False)
    if left()<20:return False
    with (o/'independent/cross.log').open('a') as f:sp.run(['zsh','.integrate/cross12.sh'],check=True,stdout=f,stderr=sp.STDOUT)
    run('bench/integrated/summary.py','r12',guard=False,limit=4)
    by={x['trial']:x for x in csv.DictReader((o/'production.csv').open()) if x['scene']==s}
    cross={x['trial']:x for x in csv.DictReader((o/'independent'/s/'combined.csv').open())}
    return any(k.startswith('neo_') and x['ok']=='True' and cross[k]['accepted']=='True' for k,x in by.items())
if s=='classroom':os.environ['INTEGRATED_SMALL_BANDS']='1'
run('.integrate/real12.py',s,limit=50)
run('.integrate/cycles12.py',s,'time',limit=68)
run('.integrate/cycles12.py',s,'ref',limit=172)
for i,k in enumerate((['64','96'] if s=='monster' else ['104','144'])):
    if i and (left() < (254 if s=='monster' else 198) or time.time()-LOCK.stat().st_mtime>335):break
    run('.integrate/real12.py',s,k,limit=122)
    if not (b/('neo_'+k+'.json')).exists():
        folder=o/'discarded'/s/('trial-'+k)
        folder.mkdir(exist_ok=False,parents=True)
        for f in (b/('neo_'+k+'.log'),b/('neo_'+k+'.png')):
            if f.exists():f.rename(folder/f.name)
        if i:raise SystemExit(76)
        continue
    run('.integrate/energy12.py','r12',s,limit=52)
    if scores(): break
screen('after timings')
if s=='monster' and not (o/'hops/monster.log').exists() and left()>173 and (b/'neo_64.json').exists():
    run('.integrate/runhops12.py','hops',limit=157)
if left()>96:
    run('.integrate/auxiliary12.py','500',limit=62)
if s=='classroom' and left()>232:
    run('.integrate/qa12.py','390',limit=90)
print(time.ctime(),'remaining',int(left()))
