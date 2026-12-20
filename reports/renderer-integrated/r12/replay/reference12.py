"""Only clean raw Cycles chunks contribute, in ascending, never repeated sample order."""
import sys,os,subprocess as sp,time,json,shutil
from pathlib import Path
sys.path.insert(0,'bench/integrated')
from locked import locked, REPORT,ROOT, LOCK
from stills import BASE,BLENDER,digest,reference
from product_controls import check
from scene_profile import from_file
if os.getenv('R12_UNSCORED')=='1':
    from nonscore12 import validation as locked
name=sys.argv[1]
assert name in ('perfume_glass','phone_dark','speaker_light')
o=REPORT/'integrated/r12'
src=BASE/f'blend/{name}.blend'
f=o/'references'/name
work=f/'chunks'
work.mkdir(parents=True,exist_ok=True)
saved=from_file(o,name)
head=(o/'revision.txt').read_text().strip()
assert digest(src)==saved['sha256'] and head==sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
script=ROOT/'bench/cycles_ref_chunked.py'
worker=ROOT/'.integrate/worker12.py'
png=f/'common.png'
args=dict(integration_audit=True,out=str(png),w=1280,h=720,spp=8192,chunk=512,device='METAL',work=str(work),source_script=str(script),original_hash=digest(script))
env=dict(os.environ,CYCLES_METAL_SPECIALIZATION_LEVEL='0',CYCLES_METAL_DISABLE_BINARY_ARCHIVES='1')
def go(opts,log):
    assert not log.exists()
    for _ in range(3):
        assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
        if time.time()+34>min(float(os.environ['INTEGRATED_STOP_AT']),LOCK.stat().st_mtime+550):raise SystemExit(74)
        job=locked([BLENDER,'-b','--factory-startup','-Y','-t','4',src,'--python-exit-code','1','-P',worker,'--',json.dumps(opts)],env=env,capture_output=True,text=True)
        if job.returncode!=75:break
        sp.run([sys.executable,('.integrate/precheck12.py' if os.getenv('R12_UNSCORED')=='1' else '.integrate/pre8.py')],check=True)
    log.write_text(job.stderr+'\n'+job.stdout)
    return job
allfiles={};offsets=[];times=[];transport=None
for start in range(0,16384,1024):
    if len(offsets)==16:break
    tag=f'part-{start:05d}'
    folder=f/tag
    log=folder.with_suffix('.log')
    out=folder.with_suffix('.json')
    if not log.exists():
        print(time.ctime(),name,'raw sample interval',start,start+1024,'accepted',len(offsets))
        job=go(dict(args,start=start,work=str(folder),spp=8192 if start<8192 else 16384),log)
        if job.returncode==76 and 'DISCARD {' in job.stderr and job.stderr.strip().endswith('None') and 'end '+os.environ['INTEGRATED_LOCK_OWNER']+' 0' in job.stderr:
            print('exclude raw interval after competing process',job.stderr.strip().splitlines()[-1][:180])
            folder.with_suffix('.rejected').touch()
            sp.run([sys.executable,('.integrate/precheck12.py' if os.getenv('R12_UNSCORED')=='1' else '.integrate/pre8.py')],check=True)
            continue
        job.check_returncode()
        r,=[json.loads(l.split(' ',1)[1]) for l in job.stdout.splitlines() if l.startswith('BLOCKS_OK ')]
        check(r['transport'],saved)
        assert r['seconds']>0 and r['start']==start and r['end']==start+1024
        r.update(head=head,source=digest(src),worker=digest(worker),script=digest(script))
        r.update(hashes={p.name:digest(p) for p in folder.glob('*.exr')})
        out.write_text(json.dumps(r,indent=2))
    if folder.with_suffix('.rejected').exists():continue
    rec=json.loads(out.read_text())
    assert rec['head']==head and rec['source']==saved['sha256'] and rec['worker']==digest(worker) and rec['script']==digest(script)
    assert 'DISCARD' not in log.read_text() and rec['start']==start and rec['end']==start+1024
    check(rec['transport'],saved)
    if transport is None:transport=rec['transport']
    assert transport==rec['transport']
    times.append(rec['seconds'])
    for off in (start,start+512):
        key=f'chunk_{off:06d}_512.exr'
        assert digest(folder/key)==rec['hashes'][key] and off not in offsets
        if not (work/key).exists():os.link(folder/key,work/key)
        assert digest(work/key)==rec['hashes'][key]
        allfiles[key]=rec['hashes'][key]
        offsets.append(off)
assert len(offsets)==len(set(allfiles.values()))==16 and len(list(work.iterdir()))==16
job=go(dict(args,accepted=offsets),f/'combine.log')
job.check_returncode()
row,=[json.loads(l.split(' ',1)[1]) for l in job.stdout.splitlines() if l.startswith('CYCLESJSON ')]
assert row['transport']==transport and len(set(row['chunk_means']))==16
row.update(first_ms=sum(times)*1000,warm_ms=sum(times)*1000,untimed_reference=True)
(f/'receipt.json').write_text(json.dumps(dict(head=head,source=digest(src),png=digest(png),linear=digest(png.with_suffix('.npy')),args=args,row=row,chunks=allfiles,source_script=digest(script),worker=digest(worker),independent_parts_s=times,offsets=offsets,specialization=0),indent=2))
reference(o/'stills',name)
print('raw reference accepted',name,offsets)
