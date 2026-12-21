"""Refuse a dirty tree, stale executable, render source drift, or an unfrozen public run."""
from pathlib import Path
import subprocess as sp, hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT.parents[1]/'neoblender-renderer/integrated/r15'
FROZEN=(OUT/'revision.txt').read_text().strip()
def git(*args):
    return sp.check_output(['git',*args],cwd=ROOT,text=True).strip()
def check(name):
    for entry in (OUT/name).read_text().splitlines():
        sig,name=entry.split('  ',1)
        with (ROOT/name).open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==sig,name
def verify():
    if not __debug__:raise RuntimeError('assertions required')
    if git('branch','--show-current')!='explore/renderer-integrated':raise RuntimeError('wrong branch')
    base=(OUT/'base.txt').read_text().strip()
    git('merge-base','--is-ancestor',FROZEN,'HEAD')
    git('diff','--quiet',base,FROZEN,'--','crates','Cargo.toml','Cargo.lock')
    first='556902f7f6995a235da414600b6c153308e971a6'
    candidate='7591f2f18d721ac425cc82986185c6a7e2f56cb5'
    git('merge-base','--is-ancestor',first,FROZEN)
    git('diff','--quiet','9256147e',first,'--','crates','Cargo.toml','Cargo.lock')
    git('diff','--quiet',first,FROZEN,'--','bench',':(exclude)bench/integrated/compat/**','neoblender_bridge')
    expected=(OUT/'native-source.txt').read_text().strip()
    assert expected in (first,candidate)
    git('diff','--quiet',expected,FROZEN,'--','crates','Cargo.toml','Cargo.lock')
    git('diff','--quiet',base,FROZEN,'--','bench','neoblender_bridge')
    assert (OUT/'recipes.json').read_bytes()==(OUT.parent/'r14'/'final2'/'recipes.json').read_bytes()
    assert (OUT/'saved-controls.json').read_bytes()==(OUT.parent/'r14'/'final2'/'saved-controls.json').read_bytes()
    for end in (['HEAD'],[],['--cached']):
        git('diff','--quiet',FROZEN,*end,'--','.',':(exclude)reports/renderer-integrated/r15/**')
    assert not git('ls-files','--others','--exclude-standard','--','bench','crates','neoblender_bridge')
    check('bench.sha256');check('runtime.sha256')
    print('VERIFIED',FROZEN,'HEAD',git('rev-parse','HEAD'),flush=True)
def release():
    verify()
    if not git('show','-s','--format=%s',FROZEN).startswith('FREEZE R15 '):
        raise RuntimeError('no signed-off release build')
    assert int(git('show','-s','--format=%ct',FROZEN))<1797837300
    assert (OUT/'freeze.txt').read_text().strip()==FROZEN
    # Bind release inputs to the version-controlled manifests, including the code of the guards.
    folder=':reports/renderer-integrated/r15/'
    for name in ('delivery.sha256','bench.sha256','features.json','saved-controls.json','recipes.json','native-source.txt','base.txt'):
        assert sp.check_output(['git','show',FROZEN+folder+name],cwd=ROOT)==(OUT/name).read_bytes(),name
    import json
    previous=json.loads(git('show',FROZEN+folder+'v13/source.json'))
    current=json.loads((OUT/'v13/source.json').read_text())
    assert current==dict(previous,head=FROZEN)
    prior=git('show',FROZEN+folder+'runtime.sha256').splitlines()
    live=(OUT/'runtime.sha256').read_text().splitlines()
    def stable(lines):
        return [x for x in lines if not x.endswith('/v13/source.json')]
    assert stable(prior)==stable(live) and len(prior)==len(live)==len(stable(live))+1
if __name__=='__main__':verify()
