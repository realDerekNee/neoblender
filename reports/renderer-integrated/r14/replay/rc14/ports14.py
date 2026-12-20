from pathlib import Path
import csv,subprocess as sp,sys
import frozen13 as f
db=f.OUT
git=f.git
if not __debug__:raise RuntimeError('assertions required')
target=git('rev-parse',sys.argv[1] if len(sys.argv)>1 else 'HEAD')
ports=list(csv.DictReader((db/'port-check.csv').open()))
assert len(ports)==38
rows=[]
for i in ports:
    git('merge-base','--is-ancestor',i['sha'],target)
    rows.append([i['entry'],i['sha'],i['sha'],'ancestor'])
def patch(rev):
    diff=sp.check_output(['git','show','--format=','--no-ext-diff',rev])
    return sp.check_output(['git','patch-id','--stable'],input=diff).decode().split()[0]
landed=[s.split()[0] for s in (db/'audit/landed.txt').read_text().splitlines()]
assert len(landed)==5
for short,local in zip('c865bcca 9256147e bbd24847 0e9fd7de 6fbbc60a'.split(),landed,strict=True):
    git('merge-base','--is-ancestor',local,target)
    assert patch(short)==patch(local)
    rows.append(['R10 '+short,git('rev-parse',short),local,patch(short)])
for short in ['384096c2','6e36967','08c7a7e','6d1550b','ec7f60d']:
    git('merge-base','--is-ancestor',short,target)
    rows.append([short,git('rev-parse',short),git('rev-parse',short),'ancestor'])
git('diff','--quiet',landed[-1],target,'--','crates','Cargo.toml','Cargo.lock')
git('diff','--quiet','9256147e',target,'--','crates','Cargo.toml','Cargo.lock')
with (db/'audit'/('ports-'+target[:8]+'.csv')).open('x') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['check','origin','landed','proof']);w.writerows(rows)
print(target,len(ports),'old entries, five R10 patches, inherited skin, cloth, R1/R3 and control checks confirmed')
