"""Audit the separate quality-only controls. No row from this file goes into scene timings."""
from pathlib import Path
import json,csv,hashlib,re
o=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
leases={r['pid']:r for r in csv.DictReader((o/'queue.csv').open()) if r['fifo_verified']=='True'}
items=[]
def check(f,tag,rev):
    text=f.read_text()
    a=re.findall(r'(?m)^([0-9T:-]{19}) lock (\d+) ',text)
    b=re.findall(r'(?m)^([0-9T:-]{19}) end (\d+) ([-0-9]+)',text)
    assert len(a)==len(b)==1 and a[0][1]==b[0][1] and b[0][2]=='0',f
    t=leases[a[0][1]]
    assert t['acquire']<=a[0][0]<=b[0][0]<=t['release'],f
    assert not re.search(r'(?m)^DISCARD|GPU Hang|kIOGPU|CPU fallback|unverified Blender|Metal retry|MTLCommandBufferErrorDomain|IOGPUCommandBufferCallbackError',text,re.I),f
    items.append(dict(group=tag,sha=rev,pid=a[0][1],start=a[0][0],end=b[0][0],log=str(f.relative_to(o)),digest=digest(f)))
head=(o/'revision.txt').read_text().strip()
assert json.loads((o/'hops/host/monster-job.json').read_text())['base']==head
check(o/'hops/host/monster.log','monster-host-diagnostic',head)
for rev in ['r7','r8']:
    base=o/('post-'+rev)
    if not (base/'receipt.json').exists():continue
    sha=(base/'revision.txt').read_text().strip()
    assert json.loads((base/'receipt.json').read_text())['head']==sha
    if rev=='r7':assert sha==head
    for mode in ('product','physics'):
        path=base/('metal-'+mode)/'integrated12'
        if not (path/'data.jsonl').exists():continue
        assert (path/'revision.txt').read_text().strip()==sha
        check(path/'run.log',rev+'-'+mode,sha)
        for suite,n in [('common',45),('needle',6)]:
            rows=list(csv.DictReader((base/f'metal-{mode}-{suite}.csv').open()))
            assert len(rows)==len({r['check'] for r in rows})==n
            print(rev,mode,suite,sum(r['passed']=='True' for r in rows),'/',n)
x=o/'physics/metal-reference/candidate'
if (x/'data.jsonl').exists():
    assert (x/'revision.txt').read_text().strip()==head
    check(x/'run.log','r1-reference',head)
for key,name in [('monster','monster-raw.json'),('monster-count','monster-count.json'),('perfume','perfume-raw.json')]:
    if (o/'hops'/name).exists():
        meta=json.loads((o/'hops'/(key+'-job.json')).read_text())
        assert meta['base']==head and meta['diagnostic_only']
        check(o/'hops'/(key+'.log'),key,head)
for f in (o/'motion').glob('*/receipt.json'):
    rec=json.loads(f.read_text())
    assert rec['holder'] in leases
    for k in ('reference','still','candidate'):assert digest(f.parent/(k+'.rgba'))==rec[k]
    check(f.parent/'log.txt',f.parent.name,rec['head'])
if items:
    with (o/'validation-only.csv').open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(items[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(items)
    print('verified',len(items),'unscored processes')
