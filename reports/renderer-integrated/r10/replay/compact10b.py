"""Post-measurement CoW storage only for identical generated geometry & map blobs."""
from pathlib import Path
import os,sys,hashlib,subprocess as sp
s=sys.argv[1]
assert s in ('classroom','monster')
base=Path('target/production')/s
d=base/'int10b'
assert (d/'neo_32.json').is_file() and (d/'neo_32joint.json').is_file()
def digest(p):
    with p.open('rb') as h:return hashlib.file_digest(h,'sha256').digest()
saved=0
for p in [d/'geometry.bin',*d.glob('map*.png')]:
    prev=base/'int9'/p.name
    if prev.is_file() and prev.stat().st_size==p.stat().st_size and digest(prev)==digest(p):
        tmp=d/(p.name+'.copy')
        assert not tmp.exists()
        sp.run(['cp','-c',prev,tmp],check=True)
        assert digest(tmp)==digest(p)
        tmp.replace(p)
        saved+=p.stat().st_size
print(s,saved,'identical bytes shared via APFS')
