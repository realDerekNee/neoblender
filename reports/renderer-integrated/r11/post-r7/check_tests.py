"""Report initial failures even if another setting or run later passes."""
import re,csv,json
from pathlib import Path
out=Path(__file__).resolve().parent
read=lambda p:p.read_text(errors='replace')
main=read(out/'workspace.log')
res=lambda s:[tuple(map(int,g)) for g in re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;',s)]
totals=list(map(sum,zip(*res(main))))
names=set(re.findall(r'^test (\S+) \.\.\. ignored',main,re.M))
assert len(names)==totals[2]
(out/'ignored.txt').write_text(''.join(n+'\n' for n in sorted(names)))
order=['focus-corrected','strict','bvh-timing','wasm-timing','directional','cpu-pre','six-metal','metal-correctness','vol-probe','network-test','dump','color','branch-window']
logs=[out/(name+'.log') for name in order]+sorted(out.glob('terminal-*.log'))+sorted(out.glob('fog-*.log'))
passed,failed={},{}
logs.extend(sorted((out/'anim').glob('*.log')))
for p in logs:
    if not p.is_file():continue
    log=read(p)
    for block in re.split(r'^running \d+ tests?\s*$',log,flags=re.M)[1:]:
        tests=re.findall(r'^test (\S+) \.\.\.(?: |$)',block,re.M)
        counts=res(block)
        if not counts:continue
        assert len(counts)==1,(p,counts)
        n,f,i=counts[0]
        hits=set(re.findall(r'^test (\S+) \.\.\. ok$',block,re.M))
        miss=set(re.findall(r'^test (\S+) \.\.\. FAILED$',block,re.M))
        miss.update(re.findall(r"thread '([^']+)' .*panicked",block))
        miss.update(set(tests).intersection(re.findall(r'^    (\S+)$',block,re.M)))
        if not i and len(tests)==n+f and len(miss)==f:
            hits=set(tests)-miss
        if len(hits)!=n or len(miss)!=f:
            print('inspect',p.name,n,f,'detected',len(hits),len(miss))
        for name in hits & names:passed.setdefault(name,[]).append(p.name)
        for name in miss & names:failed.setdefault(name,[]).append(p.name)
rows=[]
for name in sorted(names):
    status='FAIL' if name in failed else 'PASS' if name in passed else 'PENDING'
    rows.append(dict(status=status,test=name,passed_in=' '.join(passed.get(name,[])),failed_in=' '.join(failed.get(name,[]))))
(out/'extra-status.txt').write_text(''.join(row['status']+' '+row['test']+'\n' for row in rows))
with (out/'extra-status.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
def count(s):return sum(r['status']==s for r in rows)
def python_passed(path):
    # Count only complete successful unittest invocations from the non-GPU suite.
    if not path.is_file():
        return None
    text = read(path)
    counts = re.findall(r'^Ran (\d+) tests? in [^\n]+\n\s*OK$', text, re.M)
    if not counts or len(counts) != len(re.findall(r'^Ran ', text, re.M)) or re.search(r'^(FAILED|ERROR|FAIL)\b', text, re.M):
        return None
    return sum(map(int, counts))

summary=dict(workspace=dict(zip(['passed','failed','ignored'],totals)),ignored={s:count(s) for s in ('PASS','FAIL','PENDING')},switch=[(res(read(out/f'switch-{k}.log')) or [[None]])[0][0] if (out/f'switch-{k}.log').is_file() else None for k in range(3)],
             python=python_passed(out/'python-cpu.log'))
(out/'tests.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
