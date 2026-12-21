"""Check complete workspace results and match every default skip to this run's own pass records."""
from pathlib import Path
import csv,json,re
root=Path(__file__).resolve().parent
def read(name):return (root/name).read_text()
rust=read('workspace.log')
totals=[sum(x) for x in zip(*[list(map(int,r)) for r in re.findall(r'test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;',rust)])]
skips=re.findall(r'^test (\S+) \.\.\. ignored',rust,re.M)
passed={}
for p in sorted(root.glob('*.log')):
    text=p.read_text()
    if 'test result: ok.' not in text or 'test result: FAILED' in text:continue
    for name,body in re.findall(r'^test (\S+) \.\.\. (.*?)(?=^test |^running \d+ tests?|\Z)',text,re.M|re.S):
        if not re.search(r'(?:^|\n)ok\s*$',body):continue
        if name in skips:passed.setdefault(name,[]).append(p.name)
miss=sorted(set(skips)-passed.keys())
print('workspace',totals,'ignored',len(skips),'unique',len(set(skips)),'covered',len(passed),'missing',miss)
assert totals[2]==len(skips)==len(set(skips))
with (root/'supplements.csv').open('w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['test','successful_supplement'])
    for name in sorted(skips):writer.writerow([name,' '.join(passed.get(name,[]))])
py={}
for group in ('python-final','python-volume9-recheck','compat-tests','delivery-recheck'):
    txt=read(group+'.log')
    counts=list(map(int,re.findall(r'^Ran (\d+) tests? in',txt,re.M)))
    assert counts and len(counts)==len(re.findall(r'^OK\b',txt,re.M)) and 'FAILED' not in txt
    py[group]=sum(counts)
print('Python',py)
physics={}
for b in ('cpu','metal'):
    for profile in ('product','physics'):
        for kind,n in [('common',45),('needle',6)]:
            tag=f'{b}-{profile}-{kind}'
            with (root/f'post-r10/{tag}.csv').open() as file:rows=list(csv.DictReader(file))
            assert len({row['check'] for row in rows})==len(rows)==n and all(row['passed']=='True' for row in rows)
            physics[tag]=n
summary=dict(workspace=totals,workspace_failed=re.findall(r'^test (\S+) \.\.\. FAILED',rust,re.M),supplements=len(passed),missing=miss,python=py,physics=physics)
print(summary['workspace_failed'],physics)
(root/'test-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
