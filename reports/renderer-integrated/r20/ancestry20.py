"""Repeat each historical ancestry check for the R20 parent. Never use historical scores."""
import csv,subprocess as sp
from pathlib import Path
r=Path(__file__).resolve().parent
p=r.parent/'r15'
src=(r/'base.txt').read_text().strip()
def git(*args):return sp.check_output(['git',*args],text=True).strip()
assert git('branch','--show-current')=='explore/renderer-integrated'
git('merge-base','--is-ancestor',src,'HEAD')
git('diff','--quiet','730e21b4',src,'--','bench','crates','neoblender_bridge','interop')
git('diff','--quiet',src,'HEAD','--','bench','crates','neoblender_bridge','interop')
rows=list(csv.reader((p/'freeze-ancestry.csv').open()))[1:]
ports=['06f948c','503b0ca','16d2567','21975e0','e3da8d9','6d72044']
notes=(r.parents[1]/'physics-audit/r3/BRANCHES.md').read_text()
for port in ports:
    assert port in notes
    if not any(b.startswith(port) for a,b,c in rows):
        rows.append(('R3 '+port,git('rev-parse',port),src))
with (r/'ancestry.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['source','integrated','checked_at','ancestor'])
    for ref,rev,old in rows:
        git('merge-base','--is-ancestor',rev,src)
        w.writerow([ref,rev,src,'yes'])
print(len(rows),'checks, all six R3 ports, no source delta')
