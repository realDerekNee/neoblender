"""Use real first-parent changes with isolated indices, preserving integration-only changes."""
from prepare20 import *
from collections import Counter
frozen={a['branch']:a for a in csv.DictReader((r/'branches.csv').open())}
records=[]
def lineage(kind,branch,parent,last):
    row=frozen['explore/lagging-'+branch]
    history=git('rev-list','--reverse','--first-parent',row['prior']+'..'+row['sha']).decode().splitlines()
    assert len(history)==int(row['new_unique'])
    prior=row['prior']
    for c in history:
        assert rev(c+'^')==prior
        files=git('diff','--name-only',prior,c,'--','bench','crates').decode().splitlines()
        patch=git('diff','--binary',prior,c,'--','bench','crates')
        if not files:
            records.append([kind,c,parent,parent,'documentation or external diagnostics',0])
            prior=c
            continue
        name='candidate' if c.startswith(last) else kind+c[:6]
        if c.startswith('e07d71f8'):name='oldExact'
        pid=git('patch-id','--stable',data=patch).split()[0].decode()
        with tempfile.TemporaryDirectory(dir=w) as tmp:
            env=dict(os.environ,GIT_INDEX_FILE=tmp+'/index')
            git('read-tree',table()[parent],env=env)
            git('apply','--check','--cached','-',data=patch,env=env)
            git('apply','--cached','-',data=patch,env=env)
            trg=git('write-tree',env=env).decode().strip()
            if name=='oldExact':
                assert trg==table()[name]
            else:
                # Persist the exact index, including both sides of renames, deletes and mode changes.
                git('diff','--check',table()[parent],trg)
                patchpath=r/'series'/(name+'.patch')
                data=git('diff','--binary',table()[parent],trg)
                if name in table():
                    assert patchpath.read_bytes()==data and table()[name]==trg
                else:
                    patchpath.write_bytes(data)
                    with (r/'stages.csv').open('a') as fp:fp.write(f'{name},local-{parent},{trg}\n')
                    with (r/'local.csv').open('a') as fp:fp.write(f'{name},{parent},{trg},{hashlib.sha256(data).hexdigest()}\n')
            own=git('diff','--binary',table()[parent],table()[name])
            assert git('patch-id','--stable',data=own).split()[0].decode()==pid
        records.append([kind,c,parent,name,pid,len(files)])
        prior,parent=c,name
    return parent
if __name__=='__main__':
    p=r.parent/'r19'
    old={a['name']:a['tree'] for a in csv.DictReader((p/'stages.csv').open())}
    if 'sceneBase' not in table():
        with (r/'stages.csv').open('a') as fp:fp.write('sceneBase,R19-policy,'+old['policy']+'\n')
        (r/'series/sceneBase-overlay.patch').write_bytes(git('diff','--binary',(r/'base.txt').read_text().strip(),old['policy'],'--','bench','crates'))
    speed=lineage('sp','speed','prior','none')
    scene=lineage('sc','scenes','sceneBase','none')
    main=lineage('hard','scenes-hard',speed,'3f66edd5')
    assert main=='candidate' and len(records)==34
    write('chain.csv',['track','commit','parent','stage','code_id','files'],records)
    for branch,stage in [('scenes',scene),('scenes-hard',main)]:
        d=frozen['explore/lagging-'+branch]
        paths=git('diff','--name-only',d['prior'],d['sha'],'--','bench','crates').decode().splitlines()
        git('diff','--exit-code',table()[stage],d['sha'],'--',*paths)
    for k in ('prior','candidate',scene, 'fixed','oldExact'):
        code=git('show',table()[k]+':crates/neoblender-render/src/oidn.rs').decode()
        if 'STILL_EXACT_GUIDES' in code:
            assert 'var("STILL_EXACT_GUIDES").as_deref() == Ok("1")' in code and 'run(&mut d, false' in code
    print(Counter(a[0] for a in records),main,table()[main])
