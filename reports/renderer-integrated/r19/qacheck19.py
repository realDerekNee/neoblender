"""Recheck the CPU/Metal and host suites against the original per-ticket evidence."""
from pathlib import Path
import csv,hashlib,json,re
r=Path(__file__).resolve().parent
e=r/'evidence'
def read(f):return json.loads(f.read_text())
def validate(label):
    root=e/label
    assert read(root/'manifest.json')['rc']==0
    return root
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def count(name,f):
    log=f.read_text(errors='replace')
    assert not re.search('GPU Hang|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry|test result: FAILED',log)
    records=re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out',log)
    assert len(records)==len(re.findall('test result:',log))>0
    sums=[sum(map(int,l)) for l in zip(*records)]
    assert sums[1]==0
    if name=='workspace':
        assert sums[4]==1
        assert 'bounded_guide_tiles_cover_every_lane_once ... ok' in log and 'tests::gpu_matches_cpu_batched_animation ...' not in log
        assert 'gpu_matches_cpu_guarded_glass_animation ... ok' in log
    else:assert sums[0]==1 and 'core_metal_bounded_guide_drains_and_never_replays ... ok' in log
    print(name,sums)
assert __debug__
count('workspace',validate('allC')/'qa/workspace.log')
visibility=validate('testVis')/'qa/workspace.log'
count('workspace',visibility)
assert all(f'animated_visibility_{test} ... ok' in visibility.read_text() for test in ('default_material_cannot_leak_between_objects','matches_still_for_shared_materials_after_refit'))
for host in ('metalC','cpuC'):
    path=validate(host)
    for profile in ('physics','product'):
        for case,n in [('common',45),('needle',6)]:
            records=list(csv.DictReader((path/f'candidate-{profile}-{case}.csv').open()))
            assert len(records)==n and all(row['passed']=='True' and row['branch']=='candidate-'+profile for row in records)
            print(host,profile,case,n)
count('drain',validate('drainC')/'qa/bounded.log')
qa=validate('qaPass')
suites=read(qa/'suites.json')
assert all(a['count']>0 and not a['rc'] and not a['failures'] and a['sha256']==digest(qa/(a['package'].replace('/','-')+'.log')) for a in suites)
children=sorted(qa.glob('test_*/run.log'))
assert len(children)==2 and all(' end '+read(qa/'manifest.json')['owner']+' 0' in f.read_text() for f in children)
print('host sets',len(suites),sum(s['count'] for s in suites),'skip',sum(s['skipped'] for s in suites),'bridge',len(children))
small=read(validate('tinyC')/'guide-small.json')
assert len(small)==8
for method in ('api','shader'):
    for lanes in (0,4):
        subset=[x for x in small if x['level']==method and x['lanes']==lanes]
        assert [z['bounded'] for z in subset]==[False,True] and len(set(z['digest'] for z in subset))==1
print('bounded',len(small))
