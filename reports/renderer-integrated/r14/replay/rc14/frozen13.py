"""Refuse a dirty tree, stale executable, render source drift, or an unfrozen public run."""
from pathlib import Path
import subprocess as sp, hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT.parents[1]/'neoblender-renderer/integrated/r14'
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
    git('diff','--quiet','9256147e',FROZEN,'--','crates','Cargo.toml','Cargo.lock')
    for end in (['HEAD'],[],['--cached']):
        git('diff','--quiet',FROZEN,*end,'--','.',':(exclude)reports/renderer-integrated/r14/**')
    assert not git('ls-files','--others','--exclude-standard','--','bench','crates','neoblender_bridge')
    check('bench.sha256');check('runtime.sha256')
    print('VERIFIED',FROZEN,'HEAD',git('rev-parse','HEAD'),flush=True)
def release():
    verify()
    if not git('show','-s','--format=%s',FROZEN).startswith('FREEZE '):
        raise RuntimeError('no signed-off release build')
    assert (OUT/'freeze.txt').read_text().strip()==FROZEN
    # Bind release inputs to the version-controlled manifests, including the code of the guards.
    folder=':reports/renderer-integrated/r14/'
    for name in ('delivery.sha256','bench.sha256','features.json','saved-controls.json','recipes.json'):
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
