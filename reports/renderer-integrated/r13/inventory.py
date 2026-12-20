"""List every upstream change before trying any implementation. Never advance a source ref."""
from pathlib import Path
import csv,json,subprocess as sp
p=Path(__file__).resolve().parent
def g(*args):return sp.check_output(['git',*args],text=True).rstrip()
base=(p/'base.txt').read_text().strip()
seen=set()
with (p/'candidates.csv').open('w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['line','commit','parent','subject','change','disposition'])
 for line in (p/'refs.txt').read_text().splitlines():
    name,ref,n=line.split()
    rows=g('log','--topo-order','--reverse','--format=%H%x09%P%x09%s',base+'..'+ref).splitlines()
    assert len(rows)==int(n)
    for item in rows:
        sha,parents,title=item.split('\t',2)
        files=g('diff','--name-only',parents.split()[0],sha).splitlines()
        kind='runtime' if any(x.startswith(('crates/','neoblender_bridge/','Cargo.')) for x in files) else 'bench/report'
        status='not enabled, suite pending' if name!='explore/huge-scenes' else 'review opt-in instance path only, default disabled'
        w.writerow([name,sha,parents,title,kind,status]);seen.add(sha)
    print(name,n)
print('unique',len(seen))
