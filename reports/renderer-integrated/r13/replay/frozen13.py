"""Resume a ticket after archiving the report without accepting any renderer changes."""
import hashlib
from pathlib import Path
import subprocess as sp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parents[1] / 'neoblender-renderer/integrated/r13'
FROZEN = 'd4b69a442f04b012b2b04eb5f411d219305547f7'


def git(*args):
    return sp.check_output(['git', *args], text=True, cwd=ROOT).strip()


def verify():
    if git('branch','--show-current') != 'explore/renderer-integrated':
        raise RuntimeError('wrong integration checkout')
    if (OUT/'revision.txt').read_text().strip()!=FROZEN:
        raise RuntimeError('unexpected frozen revision')
    git('merge-base','--is-ancestor',FROZEN,'HEAD')
    exclude = [':(exclude)reports/renderer-integrated/r13/**', ':(exclude)bench/integrated/equal_noise.py',
               ':(exclude)bench/integrated/test_equal_noise.py']
    for end in (['HEAD'],[],['--cached']):
        git('diff','--quiet',FROZEN,*end,'--','.',*exclude)
    if git('ls-files','--others','--exclude-standard','--','bench','crates','neoblender_bridge'):
        raise RuntimeError('untracked bench or source files')
    for name in ('runtime.sha256','bench.sha256'):
        for line in (OUT/name).read_text().splitlines():
            sig,raw=line.split('  ',1)
            p=ROOT/raw
            with p.open('rb') as stream:
                h=hashlib.sha256()
                for data in iter(lambda: stream.read(1024*1024),b''):h.update(data)
            if h.hexdigest()!=sig:
                raise ValueError(f'frozen file changed: {raw}')
    print('FROZEN',FROZEN,'REPORT_HEAD',git('rev-parse','HEAD'),flush=True)


if __name__=='__main__':
    verify()
