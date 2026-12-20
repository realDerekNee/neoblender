import csv,subprocess as sp
from pathlib import Path
import lane13 as l
def git(*a):return sp.check_output(['git',*a],text=True).strip()
rows=list(csv.DictReader((l.old/'port-check.csv').open()))
ports=[r['entry'] for r in rows if r['entry'].startswith('audit/port-')]
assert len(ports)==len(set(ports))==6
for short in ['9d302e63','2198307c','85240dbd','fc23a40c','384096c2','92a4d9f2','d4b69a44']:
 sha=git('rev-parse',short)
 if sha not in [r['sha'] for r in rows]:rows.append(dict(entry=short,sha=sha,subject=git('show','--no-patch','--format=%s',sha)))
for r in rows:
 assert sp.run(['git','merge-base','--is-ancestor',r['sha'],l.head]).returncode==0,r
 r['ancestor']='yes'
with (l.o/'port-check.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['entry','sha','ancestor','subject'],lineterminator='\n');w.writeheader();w.writerows(rows)
print(len(rows),'commits,',len(ports),'ports')
with (l.o/'previews.txt').open('w') as f:
 for line in (l.o/'refs.txt').read_text().splitlines():
    name,ref,n=line.split()
    p=sp.run(['git','merge-tree','--write-tree','--name-only',l.head,ref],text=True,capture_output=True)
    print(name,ref,p.returncode,file=f)
    print(p.stdout,p.stderr,file=f)
    print(name,p.returncode,sum(x.startswith('CONFLICT') for x in p.stdout.splitlines()))
