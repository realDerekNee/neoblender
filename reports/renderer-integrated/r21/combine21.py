"""Make a common reference after all untimed strips are safely off the queue."""
from common21 import *
from collections import defaultdict
import numpy as np
label,_,key,*names=sys.argv[1:]
assert key in ('scanlands','racing-car')
out=start(label)
bind('candidate','instanced')
source=l.read(l.old/'readme-preflight/sources.json')[key]
src=l.report.parent/'.scene-library/dl'/source['source']
assert src.stat().st_size==source['size'] and source['sha256']==l.digest(src)
store=w/'tmp'/('segments-'+key)
gate=w/'tmp'/('ready-'+key)
assert gate.exists()
verify=r/'evidence'/gate.read_text()
assert l.read(verify/'manifest.json')['rc']==0
assert l.read(verify/'equivalence.json')['rms']<.00001
seq=defaultdict(list)
seen=set()
log=[]
base=None
for name in names:
    part=r/'evidence'/name
    lease=l.read(part/'manifest.json')
    proof=l.read(part/'ref/result.json')
    data=proof['result']
    inp=l.read(part/'input.json')
    assert inp['tree']==stages['candidate'] and inp['source']==source and inp['owner']==lease['owner']
    assert not lease['rc'] and lease['owner'] not in seen and not l.read(r/(name+'-safety.json'))['device']
    seen.add(lease['owner'])
    expected,=[h for i,n,h in lease['files'] if i=='ref/result.json']
    assert expected==l.digest(part/'ref/result.json')
    if base is None:base=data.copy()
    assert all(base[x]==data[x] for x in ['transport','configured','project_device','version'])
    rec=proof['slice']
    row,=data['rows']
    lo,hi=rec['lo'],rec['hi']
    assert row['seed']==rec['seed'] and row['spp']==rec['spp']==256
    ms,=row['ms']
    path=store/(name+'.npz')
    code=l.digest(path)
    assert code==row['rgb_sha256'] and 0<ms
    log.append(dict(label=name,lease=lease['owner'],seed=row['seed'],start=lo,end=hi,sha=code,ms=ms))
    seq[row['seed']].append([str(path),code,lo,hi])
assert set(seq)=={233,9941}
for seed,parts in seq.items():
    assert [i for path,code,lo,hi in parts for i in range(lo,hi)]==list(range(1080))
assert len(set(z['sha'] for z in log))==len(log)
dest=out/'ref';dest.mkdir()
request=dict(ctl=base['transport'],configured=base['configured'],version=base['version'],dest=str(dest),
    jobs=[dict(spp=256,seed=i,slices=seq[i]) for i in (233,9941)])
p=l.launch(out/'merge',[l.blender,'-b','--factory-startup','-Y',src,'--python-exit-code',2,'-P',r/'combine_blender21.py','--',json.dumps(request)])
rows=[json.loads(x[7:]) for x in p.stdout.splitlines() if x.startswith('STITCH ')]
assert [(z['spp'],z['seed']) for z in rows]==[(256,233),(256,9941)]
assert rows[0]['rgb_sha256']!=rows[1]['rgb_sha256']
l.write(dict(label=label,source=source,owner=l.owner,tree=l.head),out/'input.json')
l.write(dict(result={**{key:base[key] for key in ('transport','version','configured','project_device')},'rows':rows},segments=log,untimed=True),dest/'result.json')
assert l.eligibility()
goal=w/'tmp'/('ref-'+key)
goal.mkdir()
for z in rows:
    f=dest/('256-%d.rgb'%z['seed'])
    assert l.digest(f)==z['rgb_sha256']
    f.rename(goal/f.name)
l.write(dict(label=label,owner=l.owner,source=source['sha256'],tree=l.head,version=base['version']),goal/'receipt.json')
