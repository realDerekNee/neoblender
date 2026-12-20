"""Fresh 16 contiguous audited blocks. Four non-overlapping Blender processes to bound Metal context lifetime."""
import os,json,sys,hashlib,subprocess as sp,time
from pathlib import Path
sys.path.insert(0,'bench/integrated')
from locked import locked, REPORT,ROOT, LOCK
from stills import BASE,BLENDER,digest,reference
from product_controls import check
from scene_profile import from_file
assert LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
o=REPORT/'integrated/r10'
name=sys.argv[1]
assert name in ('perfume_glass','phone_dark','speaker_light')
f=o/'references'/name
f.mkdir(parents=True,exist_ok=False)
src=BASE/f'blend/{name}.blend'
saved=from_file(o,name)
assert digest(src)==saved['sha256']
head=sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
assert head==(o/'revision.txt').read_text().strip()
png=f/'common.png'
work=f/'chunks'
work.mkdir()
args=dict(integration_audit=True,out=str(png),w=1280,h=720,spp=8192,chunk=512,device='METAL',work=str(work))
script=ROOT/'bench/cycles_ref_chunked.py'
env=dict(os.environ,CYCLES_METAL_SPECIALIZATION_LEVEL='0',CYCLES_METAL_DISABLE_BINARY_ARCHIVES='1')
allfiles={}
times=[]
for i in range(4):
    print(time.ctime(),name,'blocks',4*i,'through',4*i+3,flush=True)
    job=locked([BLENDER,'-b','--factory-startup','-Y','-t','4',src,'--python-exit-code','1','-P','.integrate/ref_worker10.py','--',json.dumps(dict(args,part=i,source_script=str(script),original_hash=digest(script)))],env=env,capture_output=True,text=True)
    (f/f'part-{i}.log').write_text(job.stderr+'\n'+job.stdout)
    job.check_returncode()
    record,=[json.loads(l.split(' ',1)[1]) for l in job.stdout.splitlines() if l.startswith('BLOCKS_OK ')]
    check(record['transport'],saved)
    assert record['part']==i and record['start']==i*2048 and record['end']==(i+1)*2048
    assert record['seconds']>0
    times.append(record['seconds'])
    names={f'chunk_{j*512:06d}_512.exr' for j in range(4*i+4)}
    assert {p.name for p in work.iterdir()}==names
    for q in sorted(work.iterdir()):
        h=digest(q)
        assert h==allfiles.get(q.name,h)
        allfiles[q.name]=h
row,=[json.loads(l.split(' ',1)[1]) for l in job.stdout.splitlines() if l.startswith('CYCLESJSON ')]
assert len(set(allfiles.values()))==16 and len(set(row['chunk_means']))==16
row.update(first_ms=sum(times)*1000,warm_ms=sum(times)*1000,untimed_reference=True)
(f/'receipt.json').write_text(json.dumps(dict(head=head,source=digest(src),png=digest(png),linear=digest(png.with_suffix('.npy')),args=args,row=row,chunks=allfiles,source_script=digest(script),worker=digest('.integrate/ref_worker10.py'),independent_parts_s=times,specialization=0),indent=2))
reference(o/'stills',name)
