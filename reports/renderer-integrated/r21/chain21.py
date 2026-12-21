"""Use real first-parent changes with isolated indices, preserving integration-only changes."""
from prepare21 import *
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
        if c.startswith("41482172"):
            path="bench/integrated/test_integration.py"
            a=git("show",table()[parent]+":"+path).decode()
            b=git("show",c+":"+path).decode()
            assert 'WF_GROUPS << 10;' in a and '((source_query as usize) << 5)' in a
            line,=[t for t in b.splitlines() if 'assertRegex(host' in t and 'wf_packed' in t]
            edit(parent,name,{path:lambda s:rep(s,'        for group in (0, 1, 3):',line+'\n        for group in (0, 1, 3):')})
            records.append([kind,c,parent,name,'manual: kept dense slot tests and added packed fog assertion',1])
            prior,parent=c,name
            continue
        if c.startswith('e9c27808') or c.startswith('60e25e5a'):
            edits={}
            note='manual: '
            for path in files:
                old=git('show',prior+':'+path).decode()
                new=git('show',c+':'+path).decode()
                current=git('show',table()[parent]+':'+path).decode()
                if path.endswith('instanced.metal'):
                    # The Studio branch uses its stratified transparency decision here.
                    needle='            if(random_f(seed)<prob){\n                if(++info.transparent>uint(cam[7].x))break;'
                    revised=needle.replace('random_f(seed)','decision')
                    old,new=[rep(x,needle,revised) for x in [old,new]]
                    note+='preserve stratification before Z reset'
                with tempfile.TemporaryDirectory(dir=w) as td:
                    fs=[Path(td)/q for q in ('current','base','new')]
                    for file,x in zip(fs,[current,old,new]):file.write_text(x)
                    merged=git('merge-file','--stdout',*map(str,fs)).decode()
                if path.endswith('oidn.rs'):
                    merged=rep(merged,'run(&mut d, false, key, color, Some(albedo), Some(normal))','run(&mut d, false, key, color, Some(albedo), Some(normal), None)')
                    note+='no still seed on fresh instanced film'
                edits[path]=lambda x,m=merged:m
            edit(parent,name,edits)
            records.append([kind,c,parent,name,note,len(edits)])
            prior,parent=c,name
            continue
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
    speed=lineage('sp','speed','prior','none')
    main=lineage('hard','scenes-hard',speed,'no')
    assert main=='hard3b7c67' and len(records)==12
    result=lineage('sc','scenes',main,'e9c27808')
    assert result=='candidate'
    write('chain.csv',['track','commit','parent','stage','code_id','files'],records)
    assert git('diff','--name-only',table()['hard1dc7db'],table()[main]).decode().splitlines()==['bench/integrated/volume-windows.json']
    for filename in ['crates/neoblender-render/src/huge/instanced.rs','crates/neoblender-render/src/huge/instanced/bands.rs']:
        git('diff','--quiet',table()['hard1dc7db'],'1dc7dbc0','--',filename)
    print(Counter(a[0] for a in records),main,table()['candidate'])
