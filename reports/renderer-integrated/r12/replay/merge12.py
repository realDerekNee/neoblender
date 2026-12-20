import re,sys,subprocess as sp,hashlib,json
from pathlib import Path
root=Path('../../neoblender-renderer/integrated/r12');index=int(sys.argv[1])
ref,tip,n=(root/'refs.txt').read_text().splitlines()[index-1].split()
def g(*args):return sp.check_output(['git',*args],text=True).strip()
def git(*args):
    r=sp.run(['git',*args],text=True,capture_output=True)
    (root/'merge.log').open('a').write(f'{index} {ref} {tip} {args[0]} {r.returncode}\n'+r.stdout+r.stderr)
    return r
assert g('branch','--show-current')=='explore/renderer-integrated'
base=g('rev-parse','--git-path','MERGE_HEAD')
if len(sys.argv)>2:
    assert g('rev-parse','MERGE_HEAD')==tip and not g('ls-files','-u')
    assert not g('diff','--name-only')
    r=git('-c','commit.gpgsign=false','commit','-m',f'Integrate {ref} {tip[:8]} for renderer R12 [skip ci]','-m','Co-authored-by: Agent.Space <noreply@agent.space>')
    assert not r.returncode,r.stderr
    print(ref,g('rev-parse','--short','HEAD'));sys.exit()
assert not Path(base).exists() and not g('status','--porcelain','-uno')
r=git('merge','--no-ff','--no-commit',tip)
print(ref,r.returncode,r.stderr[:159])
paths=g('diff','--name-only','--diff-filter=U').splitlines()
assert not r.returncode or paths, r.stderr
o=root/f'conflicts-{index}';o.mkdir(exist_ok=True)
(o/'stages.txt').write_text(g('ls-files','-u')+'\n')
files={}
for f in paths:
    p=Path(f);s=p.read_text() if p.is_file() else ''
    ms=list(re.finditer(r'^<<<<<<< .*?\n(.*?)^=======\n(.*?)^>>>>>>> .*?\n',s,re.S|re.M));print(f,len(ms))
    files[f]=[]
    for j,m in enumerate(ms):
        a,b=m.groups()
        files[f].append(dict(id=j,line=s.count('\n',0,m.start())+1,ours=a.count('\n'),theirs=b.count('\n'),ours_id=hashlib.sha256(a.encode()).hexdigest()[:10],theirs_id=hashlib.sha256(b.encode()).hexdigest()[:10]))
(o/'blocks.json').write_text(json.dumps(files,indent=2)+'\n')
