"""Branch from the reconciled upstream tree BEFORE all three local camera/sky overlays."""
from edit18 import *
def snapshot(k):
    return {z['name']:z['tree'] for z in csv.DictReader((r/'stages.csv').open())}[k]
incoming=git('rev-parse','362d9d26').decode().strip()
assert git('rev-parse',incoming+'^').decode().strip().startswith('df64e10c')
assert not git('diff','--name-only',incoming,snapshot('safeHard'),'--','bench/huge')
def apply_index(parent,stage,diffs):
    base=snapshot(parent)
    with tempfile.TemporaryDirectory(dir=w) as td:
        env=dict(os.environ,GIT_INDEX_FILE=td+'/replay')
        git('read-tree',base,env=env)
        for patch in diffs:
            check=sp.run(['git','apply','--cached','--check','-'],input=patch,env=env,stderr=sp.PIPE)
            if check.returncode==0:
                git('apply','--cached','-',data=patch,env=env)
            else:
                print(check.stderr.decode())
                job=sp.run(['git','apply','--3way','--cached','-'],input=patch,env=env,stderr=sp.PIPE)
                print(job.stderr.decode())
                if job.returncode:
                    path='crates/neoblender-render/src/huge/instanced.rs'
                    assert stage=='up362' and git('diff','--cached','--diff-filter=U','--name-only',env=env).decode().strip()==path
                    old=git('show',base+':'+path).decode()
                    assert old==git('show',':2:'+path,env=env).decode()
                    theirs=git('show',incoming+':'+path).decode()
                    def part(start,end):
                        return start+theirs.split(start,1)[1].split(end,1)[0]
                    def apply_blocks(value):
                        for block,anchor in [
                            (part('/// Specialize only properties shared','/// Bound simultaneous'),'/// Bound simultaneous'),
                            (part('    let light_code = lamp_defines','    let ranged ='),'    let ranged ='),
                            (part('    report["lamp_defines"]','    report["distance_lights"]'),'    report["distance_lights"]'),
                            (part('    #[test]\n    fn lamp_specialization_requires','    #[test]\n    fn batching_respects'),'    #[test]\n    fn batching_respects')]:
                            value=rep(value,anchor,block+anchor)
                        return value
                    assert apply_blocks(git('show',incoming+'^:'+path).decode())==theirs
                    content=apply_blocks(old)
                    for symbol in ['wave_rows','lamp_defines','lamp_specialization_requires','wave_commands_bound']:
                        assert content.count('fn '+symbol)==1
                    oid=git('hash-object','-w','--stdin',data=content.encode()).decode().strip()
                    git('update-index','--add','--cacheinfo','100644,'+oid+','+path,env=env)
        names=git('diff','--cached','--name-only',base,env=env).decode().splitlines()
        assert names and all(not k.startswith('bench/huge/') for k in names)
        replacements={k:(lambda s,k=k:git('show',':'+k,env=env).decode()) for k in names}
        edit(parent,stage,replacements)
        assert git('write-tree',env=env).decode().strip()==snapshot(stage)
apply_index('safeHard','upBase',[(r/'series'/f'{k}.patch').read_bytes() for k in ('hardCache','unified','candidate')])
apply_index('upBase','up362',[git('diff','--binary',incoming+'^',incoming)])
assert not git('diff','--name-only',incoming,snapshot('up362'),'--','bench/huge')
with (r/'upstream.csv').open('w') as f:
    rows=csv.writer(f,lineterminator='\n')
    rows.writerow(['origin','file','remote_blob','up362_blob','identical'])
    for name in ('bench/huge/bridge/node_graph.py','bench/huge/light_range.py','bench/huge/instanced.py'):
        a,b=[git('rev-parse',k+':'+name).decode().strip() for k in (incoming,snapshot('up362'))]
        assert a==b
        rows.writerow((incoming,name,a,b,a==b))
print('source provenance OK')
