import sys,subprocess as sp,time,os,json
from pathlib import Path
sys.path.insert(0,'bench/integrated')
from locked import LOCK,REPORT
o=REPORT/'integrated/r11'
label=sys.argv[1]
s=label.split('-')[0]
def left():
    assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
    return min(LOCK.stat().st_mtime+554,float(os.environ['INTEGRATED_STOP_AT']))-time.time()
def run(*args,reserve=15,check=False):
    print(time.ctime(),int(left()),*args)
    if left()<reserve:
        print('defer',*args)
        return False
    r=sp.run([sys.executable,*args])
    if r.returncode:
        print('FAILED',r.returncode,*args)
        if check:r.check_returncode()
        return False
    return True
def verify():
    assert (o/'ready').exists()
    assert (o/'revision.txt').read_text().strip()==sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
    for f in ['executables.sha256','probes.sha256']:
        if (o/f).is_file():sp.run(['shasum','-a256','-c',o/f],check=True,stdout=sp.DEVNULL)
verify()
run('.integrate/pre8.py',check=True)
if s in ('classroom','monster'):
    if label in ('classroom-bands','classroom-short'):
        os.environ['INTEGRATED_SMALL_BANDS']='1'
        if label=='classroom-short':os.environ['INTEGRATED_PACED']='1'
    if not (o/'metal-ok').exists() and run('.integrate/shader11.py',reserve=130):
        (o/'metal-ok').write_text(time.ctime())
    b=Path('target/production')/s/'int11'
    c=run('.integrate/cycles11.py',s,'ref',reserve=125)
    if not c and any('GPU Hang' in f.read_text() or 'kIOGPU' in f.read_text() for f in b.glob('cycles*log')):
        raise SystemExit(76)
    if not (b/'cycles_32.log').exists():
        run('.integrate/cycles11.py',s,'time',reserve=70)
    if (o/'metal-ok').exists():
        for level in (['352'] if label=='classroom-short' else ['112','152'] if label=='classroom-bands' else ['80','128','160'] if s=='classroom' else ['64','96','128']):
            if (b/f'neo_{level}.log').exists():continue
            if not run('.integrate/real11.py',s,level,reserve=380 if label=='classroom-short' else 135):raise SystemExit(76)
            if not (b/f'neo_{level}.json').exists():continue
            if not c and left()>145 and not (b/'cycles_512r.json').exists():
                c=run('.integrate/finish11.py',s,reserve=115)
            if c and (b/'cycles_32.json').exists():
                run('bench/integrated/measure.py','r11','production')
                cross=sp.run(['zsh','.integrate/cross11.sh'],stdout=(o/'independent/cross.log').open('w'),stderr=sp.STDOUT)
                if cross.returncode:print('check independent reference logs')
                if (o/'probes.sha256').exists() and (b/f'neo_{level}.json').exists():
                    if not run('.integrate/energy11.py','r11',s,reserve=116 if label=='classroom-short' else 48):raise SystemExit(76)
                import csv
                f=o/'production.csv'
                g=o/'independent'/s/'combined.csv'
                if f.exists() and any(x['scene']==s and x['trial']=='neo_'+level and x['ok']=='True' for x in csv.DictReader(f.open())):
                    if not g.exists() or any(x['trial']=='neo_'+level and x['accepted']=='True' for x in csv.DictReader(g.open())):break
                if left()<278:break
        if s=='classroom' and left()>380 and not (b/'neo_32.log').exists() and any(b.glob('neo_[0-9]*.json')):
            # Same budget as R10 for cost attribution. Accept only actual completed measurements.
            if run('.integrate/real11.py',s,'32',reserve=72) and (b/'neo_32.json').exists():
                run('.integrate/energy11.py','r11',s,reserve=45)
                run('bench/integrated/measure.py','r11','production')
        if s=='classroom' and left()>293 and not (o/'profile/classroom/cost_histogram.log').exists():run('.integrate/real11.py',s,'histogram')
    if (o/'metal-ok').exists() and (o/'probes.sha256').exists() and left()>274 and not (o/'post-r6/metal.log').exists():
        with (o/'post-r6/metal.log').open('x') as f:
            rc=sp.run([sys.executable,'.integrate/r6gate11.py','metal'],stdout=f,stderr=sp.STDOUT).returncode
            print('R6',rc)
        if rc==0 and left()>166 and not (o/'physics/metal-reference.csv').exists():
            run('bench/integrated/physical.py','r11','metal-reference')
    if left()>291 and (o/'physics/metal-reference.csv').exists() and not (o/'physics/motion').exists():
        run('bench/integrated/physical.py','r11','motion',reserve=70)
    # At most one timed scene. Use the remainder for repository checks.
    if label in ('classroom-bands','classroom-short'):
        os.environ.pop('INTEGRATED_SMALL_BANDS',None)
        os.environ.pop('INTEGRATED_PACED',None)
        if left()>130 and not (o/'cloth/full.log').exists():
            if not run('.integrate/clothfull11.py','primary',reserve=98):
                if (o/'cloth/full.log').is_file() and 'kIOGPU' in (o/'cloth/full.log').read_text():raise SystemExit(76)
        if left()>131 and not (o/'workspace.log').exists():
            run('.integrate/checks11.py',reserve=123)
        if left()>214 and (o/'six-metal.log').exists() and not (o/'metal-correctness.log').exists():
            run('.integrate/verify11.py',reserve=182)
    if left()>338 and not (o/'cloth/quad.log').exists():
        run('.integrate/cloth11.py',reserve=154)
    if left()>274 and not (o/'anim/scene.log').exists():
        run('.integrate/anim11.py',reserve=112)
else:
    run('.integrate/more11.py',label,check=True)
print(time.ctime(),'returning with headroom',int(left()))
