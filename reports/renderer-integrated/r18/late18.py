from edit18 import *
from inherited18 import port
import re
speed='351158b8'
scenes='df64e10c'
hard='6e4a5f63'
common='66709ca864ab3d800aba69f7796d7a34fe72cc6a'
def get(*args):return git(*args).decode().strip()
def sequence(*args):return get('rev-list','--reverse','--topo-order',*args).splitlines()
def full(c):return get('rev-parse',c)
assert get('merge-base',scenes,hard)==common
for end in (scenes,hard):
    git('merge-base','--is-ancestor',common,end)
assert sequence(hard,'--not',scenes)==sequence(common+'..'+hard)
steps=[('generic','054c410f'),('emitter','20bea509'),('speedReport','351158b8'),('cameraNew','990e65b3'),('texGuard','df64e10c'),
       ('mixedAO','9410b46f'),('bands','ec82d9a2'),('noisy','0a2b85db'),('width','3c54175d'),('depth','6e4a5f63')]
assert [full(i) for _,i in steps]==sequence('28c949de..'+speed)+sequence('6f182930..'+scenes)+sequence(hard,'--not',scenes)
def delta(c):return git('diff','--binary',c+'^',c)
def pid(c):return git('patch-id','--stable',data=delta(c)).decode().split()[0]
seen={pid(z):z for z in sequence(common+'..6f182930')+sequence('0e86a630..28c949de')}
if not (r/'late.csv').exists():
 with (r/'late.csv').open('w') as fp:
    a=csv.writer(fp,lineterminator='\n')
    a.writerow(['name','sha','subject','patch_id','exact_prior'])
    for n,c in steps:
        h=pid(c);a.writerow([n,full(c),get('show','-s','--format=%s',c),h,seen.get(h,'')])
        seen.setdefault(h,c)
def blob(c,f):
    return git('show',c+':'+f) if git('ls-tree',c,'--',f) else b''
def merge(parent,name,c):
    t={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
    if name in t:return name
    if (w/'resolve'/name/'already').exists():return parent
    tree=t[parent]
    changes={}
    conflicts=[]
    path=w/'resolve'/name
    path.mkdir(parents=True,exist_ok=True)
    info=[]
    for f in get('diff','--name-only',c+'^',c).splitlines():
        assert f.startswith(('bench/','crates/'))
        old,cur,inc=blob(c+'^',f),blob(tree,f),blob(c,f)
        assert inc
        if cur==inc:
            how='identical'
            data=cur
        elif old==cur:
            how='clean'
            data=inc
        else:
            k=path/f
            k.parent.mkdir(parents=True,exist_ok=True)
            inputs=[]
            for kind,raw in zip(('ours','base','incoming'),[cur,old,inc]):
                inputs.append(str(k)+'.'+kind)
                Path(inputs[-1]).write_bytes(raw)
            a=sp.run(['git','merge-file','-p','--diff3','-L','ours','-L','base','-L','incoming',*inputs],capture_output=True)
            assert a.returncode in range(128)
            data=a.stdout
            how='three-way'
            if a.returncode:
                Path(str(k)+'.markers').write_bytes(data)
                how='manual-'+str(a.returncode)
                if not k.exists():conflicts.append([f,a.returncode]);continue
                data=k.read_bytes()
                assert not re.search(rb'(?m)^(?:<<<<<<<|=======|\|\|\|\|\|\|\||>>>>>>>)',data)
        info.append([name,c,f,how,'different' if data!=cur else 'same',hashlib.sha256(data).hexdigest()])
        if data!=cur:changes[f]=lambda _,b=data:b.decode()
    if conflicts:
        print('resolve',name,conflicts)
        raise SystemExit(2)
    if changes:
        edit(parent,name,changes)
    else:(path/'already').write_text(tree)
    with (r/'reconciliation.csv').open('a') as fp:csv.writer(fp,lineterminator='\n').writerows(info)
    return name if changes else parent
top='seeds'
for n,c in steps:
    if n!='speedReport':top=merge(top,n,c)
print('final',top)
