"""Re-merge only duplicated physical port paths across audit-free development ranges."""
import sys,re,subprocess as sp,json
from pathlib import Path
from h9 import conflicts,show,pat
ranges=[
[('79549399','3fe1c808'),('71ef8339','3fcc534b'),('d1ab6d80','53fb9c25')],
[('832ed7fb^','832ed7fb'),('6752611b','3b833dcd')],
[('40404a8a','36b9970b'),('4ecaaed5','51aa20b0')],
[('9eb95d7a','24cc32a2')],
[('7561d545','7acd5646'),('f47e8839','460fd7cf')],
[('558a28de^','558a28de')],
[('709a556b','1895c44f')]]
def g(*args):return sp.check_output(['git',*args])
def ss(*args):return g(*args).decode().strip()
k=int(sys.argv[1]);n=int(sys.argv[2])
o=Path('../../neoblender-renderer/integrated/r9')/f'conflicts-{k}'
b=Path('.integrate')/f'tmp9-{k}';b.mkdir(exist_ok=True)
target='crates/neoblender-render/'
if n==0:
    paths=[f for f in conflicts() if f.startswith(target) and Path(f).is_file()]
    for f in paths:
        p=Path(f)
        x=b/p.name;assert not x.exists()
        x.write_bytes(p.read_bytes())
        p.write_bytes(g('show','HEAD:'+f))
    (o/'normalized.json').write_text(json.dumps(dict(paths=paths,ranges=ranges[k-1]),indent=2))
    (o/'upstream.txt').write_bytes(g('log','--reverse','--format=%h %s','HEAD..MERGE_HEAD','--',target))
elif n>0:
    paths=json.loads((o/'normalized.json').read_text())['paths']
    assert all('<<<<<<<' not in Path(f).read_text() for f in paths)
    start,end=ranges[k-1][n-1]
    touched=set(ss('diff','--name-only',start,end,'--',target).splitlines())
    summary={}
    for f in paths:
        if f not in touched: continue
        p=Path(f)
        for part,rev in [('base',start),('delta',end)]:
            (b/part).write_bytes(g('show',rev+':'+f))
        r=sp.run(['git','merge-file','-p','-L','HEAD','-L',start,'-L',end,str(p),str(b/'base'),str(b/'delta')],capture_output=True)
        assert r.returncode<128, r.stderr
        p.write_bytes(r.stdout)
        ms=list(re.finditer(pat,p.read_text(),re.S|re.M));assert len(ms)==r.returncode
        summary[f]=[dict(id=j,line=r.stdout[:0].count(b'\n')+p.read_text().count('\n',0,m.start())+1,ours=m.group(1).count('\n'),theirs=m.group(2).count('\n')) for j,m in enumerate(ms)]
        if ms:
            show(p,None,28)
            (b/(p.name+'.'+str(n))).write_bytes(r.stdout)
    (o/f'overlap-{n}.json').write_text(json.dumps(summary,indent=2))
