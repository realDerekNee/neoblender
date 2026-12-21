"""Reuse identical R16 files as independent APFS clones. No results or timings are copied between trials."""
from receipts16 import *
import sys,subprocess as sp
groups={}
total=0
for arg in sys.argv[1:]:
    assert arg in ('water','reel','monster','classroom','junk','springNative','perfumeGuide')
    for p in sorted((r/arg).rglob('*')):
        if p.suffix not in {'.mp4','.f32','.png','.rgb'} or not p.is_file():continue
        assert p.resolve()==p and r in p.parents
        size=p.stat().st_size
        if size<200000:continue
        key=size,sha(p)
        if key not in groups:
            groups[key]=p
            continue
        tmp=p.with_suffix('.clone')
        assert not tmp.exists()
        sp.run(['cp','-c',groups[key],tmp],check=True)
        assert sha(tmp)==sha(p)==key[1]
        tmp.replace(p)
        total+=size
print('verified independent APFS clones',total)
