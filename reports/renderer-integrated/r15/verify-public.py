"""Reconcile the portable R15 records without a GPU, prior worktrees or holdout data."""
from pathlib import Path
import csv, hashlib, json, math, statistics
root=Path(__file__).resolve().parent
def load(p):return json.loads((root/p).read_text())
def sha(p):return hashlib.sha256((root/p).read_bytes()).hexdigest()
def rows(p):
    with (root/p).open() as f:return list(csv.DictReader(f))
def equal(x,y):return math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-9)
if not __debug__:raise RuntimeError('revalidation requires Python assertions')
meta=load('final/registry.json')
head=meta['head']
assert head==(root/'revision.txt').read_text().strip()==(root/'freeze.txt').read_text().strip()
assert len(meta['suite'])==len(set(meta['suite']))==10 and load('final/internal.json') is None
assert not load('final/errors.json')
grid=rows('final/summary.csv')
assert [x['scene'] for x in grid[:10]]==meta['suite']
assert len(grid)==14 and all(x['result']=='封存' and x['untuned']=='True' and not x['owner'] and not x['ratio'] for x in grid[10:])
proof=load('final/verified.json')
tickets=rows('all-tickets.csv')
cert={x['scene']:x for x in rows('final/certified.csv')}
assert len(tickets)==len({x['pid'] for x in tickets})==21
assert all(0<int(x['fifo_held_s'])<570 if x['released'] else x['status']=='interrupted' and x['stale_removed'] and not x['fifo_held_s'] for x in tickets)
assert all(x['taken']>=(prior['released'] or prior['stale_removed']) for prior,x in zip(tickets,tickets[1:]))
assert all((x['status']=='0')==(x['complete_clean']=='True') for x in tickets)
t={x['pid']:x for x in tickets}
assert {x['pid'] for x in tickets if x['status']!='0'}=={'25761','26385','31231','38856','40588','44702','45597'}
passes=0;wins=0
for row in grid[:10]:
    key=row['scene']
    assert row['head']==head and row['physical']=='True' and row['untuned']=='False'
    assert row['machine']==meta['machine'] and row['blender']==meta['blender']
    if row['certified']=='False':
        assert not any(row[k] for k in ('cycles_ms','neo_ms','ratio')) and key not in cert and not proof.get(key)
        continue
    matches=cert[key];owner=row['owner'];z=proof[key]
    assert t[owner]['folder']=='final' and t[owner]['key']==key and t[owner]['complete_clean']=='True'
    assert matches['build']==z['head']==t[owner]['head']==head and z['owner']==owner
    trials=rows('final/'+z['evidence'])
    cy,=[d for d in trials if d['tag']=='cycles']
    picked=[d for d in trials if d['tag']==z['tag'] and int(d['cap'])==z['cap']]
    seeds=[365,2027,7919] if key in ['phone_dark','speaker_light'] else [17431]
    assert sorted(int(d['seed']) for d in picked)==seeds
    for d in [cy,*picked]:
        assert d['head']==head and d['owner']==owner and d['clean']=='True'
        assert d['ref']==cy['ref']==matches['common_reference'] and d['raw']!=d['ref']
        assert 0<float(d['ms'])<math.inf and 0<=float(d['noise_pct'])<=float(cy['noise_pct'])
        assert abs(float(d['bias_pct']))<=2 and max(map(abs,json.loads(d['rgb_pct'])))<=3
        assert d['energy_ok']=='True' and d['noise_ok']=='True'
    cm=float(cy['ms']); nm=statistics.median(float(d['ms']) for d in picked)
    for record in [row,matches]:
        assert equal(record['cycles_ms'],cm) and equal(record['neo_ms'],nm) and equal(record['ratio'],cm/nm)
    assert equal(matches['target_ms'],cm/10) and equal(matches['excess_ms'],nm-cm/10)
    passes+=1
    wins+=int(cm>nm)
assert len(cert)==passes==5 and wins==4
perfume=[p for p in rows('final/products.csv') if p['scene']=='perfume_glass' and p['tier']!='cycles']
assert len(perfume)==9 and all(p['energy_ok']==p['noise_ok']=='True' and p['selected']=='False' for p in perfume)
assert len(list((root/'final/review').glob('*.png')))==9
review=load('final/review/evidence.json')
assert review['head']==head and review['scale']==2 and review['owner']==t['30131']['pid']
assert len(review['results'])==9 and {x['name'] for x in review['results']}=={x['tier'] for x in perfume}
for image in review['results']:
    assert sha('final/review/'+image['name']+'.png')==image['sha']
    assert next(x for x in perfume if x['tier']==image['name'])['linear_sha']==image['raw']
film=load('final/film/partial.json')
assert not film['certified'] and film['ratio'] is None and film['head']==head and film['neo_frames']==181
end=0
for v in rows('final/film/segments.csv'):
    assert int(v['first'])==end and v['head']==head and t[v['owner']]['status']=='0'
    end+=int(v['frames'])
    assert int(v['end_exclusive'])==end
assert end==film['cycles_ok_frames']==120
for x in ['final/film/cycles-120','water-fresh/water/job-raw']:
    assert 'kIOGPUCommandBufferCallbackErrorInnocentVictim' in (root/x/'run.log').read_text()
for p in ('cpu','metal'):
    for model in ('product','physics'):
        for k,n in [('common',45),('needle',6)]:
            base=rows(f'post-r10/{p}-{model}-{k}.csv')
            assert len(base)==len({x['check'] for x in base})==n and all(x['passed']=='True' for x in base)
            if p=='cpu':
                after=rows(f'qa-crop/{p}-{model}-{k}.csv')
                assert {(x['check'],x['limit'],x['passed']) for x in base}=={(x['check'],x['limit'],x['passed']) for x in after}
qa=load('qa-crop/physical.json')
assert load('library/result.json')['patch']==sha('window/intrinsic-energy.patch')==qa['patch']
assert all(len(v['raw'])==35 and not v['delta'] for v in qa['profiles'].values())
assert load('library/result.json')['changes']==['tests::gpu_matches_cpu_in_a_window']
assert load('test-summary.json')['workspace']==[741,1,53]
assert load('test-summary.json')['supplements']==53
pairs=rows('window/compare.csv')
assert len(pairs)==23 and sum(float(x['delta_db'])>0 for x in pairs)==22 and sum(x['unchanged']=='True' for x in pairs)==1
assert float(pairs[0]['base_db'])<38<float(pairs[0]['patch_db'])
sheet=rows('candidate/sheet.csv')
assert len(sheet)==36 and sum(x['negative_control']=='True' for x in sheet)==24
assert all(x['unchanged']=='True' if x['negative_control']=='True' else float(x['error_after'])<float(x['error_before']) for x in sheet)
motion=rows('motion/summary.csv')
assert {x['variant'] for x in motion}=={'transport','transport-zero','denoise'} and len(motion)==3
for x in motion:
    assert int(x['total'])==17 and ((int(x['matching_frames'])==17 and float(x['temporal_ratio'])<=1.10)==(x['passes']=='True'))
print('R15',head,'verified',passes,'of 10,',wins,'faster, no aggregate. 4 holdouts sealed. 21 tickets reconciled.')
