from pathlib import Path
import csv, subprocess as sp
z=Path(__file__).resolve().parent
def g(*args):return sp.check_output(['git',*args]).decode().strip()
def patch(k):
    x=sp.check_output(['git','show','--no-ext-diff','-U0',k])
    return sp.check_output(['git','patch-id','--stable'],input=x).decode().split()[0]
head=(z/'revision.txt').read_text().strip()
base=(z/'parent.txt').read_text().strip()
src=[l.split()[0] for l in (z/'picks.txt').read_text().splitlines()]
picked=(z/'pre-fix/revision.txt').read_text().strip()
assert g('rev-parse',head+'^')==picked
dst=g('rev-list','--reverse',base+'..'+picked).splitlines()
def edits(c):
    # Context lines can differ on the destination. Require exact file names, order and +/- lines.
    return [l for l in g('show','--format=','--no-ext-diff','-U0',c).splitlines() if l.startswith(('diff --git ','+','-'))]
assert len(src)==len(dst)==2
with (z/'mapping.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['order','port','integrated','patch_id_zero_context'])
    for i,(a,b) in enumerate(zip(src,dst),1):
        assert edits(a)==edits(b) and patch(a)==patch(b),(i,a,b)
        assert g('show','-s','--format=%B',b).endswith('Co-authored-by: Agent.Space <noreply@agent.space>')
        w.writerow([i,a,b,patch(a)])
        print(i,a[:9],b[:9])
for r in csv.DictReader((z.parent/'port-check.csv').open()):
    sp.run(['git','merge-base','--is-ancestor',r['sha'],head],check=True)
print('verified frozen lineage and both edit streams and zero-context stable patch IDs')
