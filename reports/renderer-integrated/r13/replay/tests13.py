"""Report explicit test names so that a count cannot conceal a skipped case."""
import csv, re
from pathlib import Path
d=Path('../../neoblender-renderer/integrated/r13')
raw=(d/'workspace.log').read_text()
counts=tuple(sum(map(int,re.findall(r'test result: [^\n]*? (\d+) '+e,raw))) for e in ('passed','failed','ignored'))
assert counts==(699,1,51)
assert 'GPU window diverges from the CPU window: 36.8 dB' in raw
explicit={}
for f in sorted(d.glob('*.log')):
    if f.stem in ['workspace','window-fusion']:continue
    text=f.read_text(errors='replace')
    if 'test result: ok.' not in text or 'test result: FAILED.' in text or 'TEST_TIMEOUT' in text:continue
    for name in re.findall(r'^test (\S+) \.\.\. ',text,re.M):
        explicit.setdefault(name,[]).append(f.name)
skips=sorted(re.findall(r'^test (\S+) \.\.\. ignored',raw,re.M))
assert len(skips)==len(set(skips))==51 and not set(skips)-explicit.keys(),set(skips)-explicit.keys()
with (d/'supplements.csv').open('w') as stream:
    w=csv.writer(stream,lineterminator='\n')
    w.writerow(['test','successful_supplement'])
    w.writerows((name,' '.join(explicit[name])) for name in skips)
for hw in ['metal','cpu']:
    for lane in ['physics','product']:
        for label,count in [('common',45),('needle',6)]:
            data=list(csv.DictReader(open(d/f'post-r8/{hw}-{lane}-{label}.csv')))
            assert len(data)==len(set(r['check'] for r in data))==count
            assert all(x['passed']=='True' for x in data)
p=(d/'python-final.log').read_text()
assert sum(map(int,re.findall(r'Ran (\d+) tests?',p)))==305 and len(re.findall(r'^OK$',p,re.M))==12
assert all((d/f'{n}.ok').is_file() for n in ['metal-correctness','switch-0','switch-1','switch-2','core-animation','python-final','cli-roundtrip','vol-probe','volume-window','fog-strict','terminal-strict-0','terminal-strict-1','wasm-timing','bvh-timing','clear-0','clear-1','test_camera_clip','test_editable_booleans','window-scene','window-strict'])
print(counts,'+ all',len(skips),'explicit + 4 x (45 + 6) + 305')
