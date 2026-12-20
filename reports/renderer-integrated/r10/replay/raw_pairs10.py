"""Finish the fourth untimed, equal-weight reference part with two short independent Cycles Metal jobs."""
import os,subprocess as sp,sys,time,hashlib,json,shutil
from pathlib import Path
import numpy as np
sys.path.insert(0,'bench/integrated')
from locked import locked,LOCK,ROOT,REPORT
from stills import BLENDER,digest
from scene_profile import from_file,require_saved,require_parts
o=REPORT/'integrated/r10'
b=ROOT/'target/production/classroom/int10'
d=o/'reference-pairs'
saved=from_file(o,'classroom')
src=Path(saved['path'])
assert digest(src)==saved['sha256'] and LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
head=(o/'revision.txt').read_text().strip()
assert head==sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
prefix='cycles_512r'
def get(p):return json.loads(p.read_text())
def check_original():
    sp.run(['shasum','-a256','-c',o/'accepted-classroom.sha256'],check=True,stdout=sp.DEVNULL)
check_original()
orig=[get(b/f'{prefix}.p{i}.json') for i in range(3)]
require_saved(saved,*orig,get(b/'cycles_32.json'))
assert [k for r in orig for k in r['seeds']]==list(range(117,129))
for i,r in enumerate(orig):
    assert r['ref'] and not r['denoise'] and r['spp']==32 and r['part']==i and r['parts']==4 and r['chunks']==4 and r['frame']==1
assert all(not (b/f'{prefix}.{suffix}').exists() for suffix in ('p3.json','p3.log','3.linear','json','png'))
def draw(job,label):
    cmd=[BLENDER,'-b','--factory-startup','-Y','--disable-depsgraph-on-file-load','-t','5',src,'--python-exit-code','2','-P','bench/production/cycles.py','--',json.dumps(job)]
    env=dict(os.environ,CYCLES_METAL_SPECIALIZATION_LEVEL='0',CYCLES_METAL_DISABLE_BINARY_ARCHIVES='1')
    print(time.ctime(),'unscored raw seeds',job['seed'],job['seed']+1,flush=True)
    res=locked(cmd,env=env,text=True,capture_output=True)
    (d/(label+'.log')).write_text(res.stderr+'\n'+res.stdout)
    if res.returncode: print(res.stderr[-800:],flush=True)
    res.check_returncode()
    r,=[json.loads(l[7:]) for l in res.stdout.splitlines() if l.startswith('RESULT ')]
    item=dict(job,**r)
    require_saved(saved,item)
    for key in ('device','applied_profile','frame','width','height','blender','spp','denoise','ref','profile','exposure','source_controls','path_limits'):
        assert item[key]==orig[0][key],key
    assert item['seeds']==[job['seed'],job['seed']+1] and len(item['ms'])==2 and min(item['ms'])>0
    assert 'Apple M4 Pro' in str(item['device'])
    (d/(label+'.json')).write_text(json.dumps(item,indent=2)+'\n')
    return item
# Do not launch the interrupted 129..132 group. These four seeds were fixed before either new process.
pair=[]
for i,seed in enumerate((133,135)):
    p=d/f'pair-{i}.log'
    assert not p.exists()
    pair.append(draw(dict(name='classroom',out=str(d),spp=32,height=1080,ref=True,profile='scene',parts=2,part=i,chunks=2,runs=1,tag='raw',seed=seed),f'pair-{i}'))
    time.sleep(1.5)
check_original()
def arr(p):
    a=np.fromfile(p,'<f8').reshape((1080,1920,4))
    assert np.isfinite(a).all()
    return a
q=[d/f'raw.{k}.linear' for k in range(2)]
assert len(set(digest(p) for p in q))==2
combined=arr(q[0])+arr(q[1])
assert not any(np.allclose(combined,arr(b/f'{prefix}.{i}.linear'),rtol=1e-5,atol=1e-6) for i in range(3))
# Keep both original pair receipts and the provenance of this linear sum.
def group(rows):
    r=dict(rows[0])
    for k in ('ms','seeds'):r[k]=[x for q in rows for x in q[k]]
    r.update(tag=prefix,out=str(b),part=3,parts=4,chunks=len(r['seeds']),seed=r['seeds'][0],reference_only=True)
    return r
p3=group(pair)
p3.update(combined_sources=['pair-0.json','pair-1.json'],linear_sha256=[digest(k) for k in q])
full=group(orig+[p3])
assert full['seeds']==list(range(117,129))+[133,134,135,136]
assert full['chunks']*full['spp']==512 and len(set(full['seeds']))==16
for k in range(3):shutil.copyfile(b/f'{prefix}.{k}.linear',d/f'{prefix}.{k}.linear')
combined.tofile(d/f'{prefix}.3.linear')
(d/f'{prefix}.json').write_text(json.dumps(full,indent=2)+'\n')
display=locked([BLENDER,'-b','--factory-startup','-Y','-t','3','--python-exit-code','2','-P','bench/production/verify_display.py','--',d/f'{prefix}.json'],text=True,capture_output=True)
(d/'display.log').write_text(display.stderr+'\n'+display.stdout)
display.check_returncode()
check_original()
for key in ['a','b','blender']:
    shutil.copyfile(d/f'{prefix}.{key}.png',b/f'{prefix}.{key}.png')
shutil.copyfile(d/f'{prefix}.blender.png',b/f'{prefix}.png')
shutil.copyfile(d/f'{prefix}.3.linear',b/f'{prefix}.3.linear')
(b/f'{prefix}.p3.json').write_text(json.dumps(p3,indent=2)+'\n')
require_parts(saved,b,full)
shutil.copyfile(d/f'{prefix}.json',b/f'{prefix}.json')
(d/'evidence.json').write_text(json.dumps(dict(head=head,source=digest(src),effective_spp=512,seeds=full['seeds'],parts=[digest(b/f'{prefix}.{k}.linear') for k in range(4)],display=digest(b/f'{prefix}.png'),specialization=0),indent=2)+'\n')
print('New 512 spp common reference verified',flush=True)
