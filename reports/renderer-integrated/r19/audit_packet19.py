"""Read-only R19 proof check runnable from either published folder with Python 3."""
from pathlib import Path
import hashlib,csv,json,statistics,re,math
assert __debug__
r=Path(__file__).resolve().parent
def load(name):return json.loads((r/name).read_bytes())
def table(name):
    with (r/name).open() as f:return list(csv.DictReader(f))
def digest(name):return hashlib.sha256((r/name).read_bytes()).hexdigest()
def near(a,b):return math.isclose(float(a),float(b),abs_tol=0.000001)
def passed(n,c):
    return n['noise_pct']<=c['noise_pct'] and all(
       0<=v['noise_pct'] and abs(v['bias_pct'])<=2 and max(map(abs,v['rgb_pct']))<=3 and
       near(max(map(abs,v['rgb_pct'])),v['worst_pct']) for v in (n,c))
facts=load('verified.json')
tree=load('builds/candidate.json')['tree']
assert tree==facts['tree']
assert len(table('ancestry.csv'))==facts['ancestry']==39
assert all(z['ancestor']=='yes' for z in table('ancestry.csv'))
assert all(z['default_enable']=='no' for z in table('admission.csv'))
assert facts['promoted']==0
ledger=table('incidents.csv')
assert len(ledger)==facts['tickets']
assert all(int(x['end'])<=int(y['start']) for x,y in zip(ledger,ledger[1:]))
assert len({z['ticket'] for z in ledger})==len(ledger)
for f in ledger:
    if f['label']=='probe73':
        assert int(f['rc']) and f['held_s']=='0'
        continue
    m=load("evidence/"+f["label"]+"/manifest.json")
    assert m['owner']==f['ticket'] and (not m['rc'])==(int(f['rc'])==0)
    assert int(f['end'])-int(f['start'])==int(f['held_s'])<=570
    for name,size,h in m['files']:
        rel='evidence/'+f['label']+'/'+name
        if (r/rel).exists():
            assert (r/rel).stat().st_size==size and digest(rel)==h,rel
tickets={x['label']:x for x in ledger}
for t in facts['physical']:
    assert t['sha256']==digest('evidence/{}/candidate-{}-{}.csv'.format(t['hardware'],t['role'],t['checks']))
    data=table("evidence/{}/candidate-{}-{}.csv".format(t["hardware"],t["role"],t["checks"]))
    assert len(data)==t['n'] and all(z['passed']=='True' for z in data)
assert len(facts['physical'])==8
assert not any(s['rc'] or s['skipped'] or s['failures'] for s in load('evidence/qaPass/suites.json'))
assert sum(s['count'] for s in load('evidence/qaPass/suites.json'))==480
assert len(table('replay.csv'))==40
for stage,parent,patch_tree,sha in csv.reader((r/'local.csv').open()):
    assert sha==digest('series/'+stage+'.patch')
spring=table('spring.csv')
assert len(spring)==8 and len({s['ticket'] for s in spring})==1
assert [s['stage'] for s in spring[:4]]==['aux','candidate','aux','candidate']
assert all(s['passes']=='True' for s in spring)
assert float(spring[4]['trace_ms'])-float(spring[5]['trace_ms'])>4000
assert load('builds/aux.json')['tree'].startswith('22bb78e2')
rows=table('matrix.csv')
assert len(rows)==len({s['scene'] for s in rows})==14
assert sum(t['suite']=='internal' for t in rows)==10
assert all(not t['to_10x_ms'] for t in rows if not t['speedup'])
from detail_gate19 import verified,subjects
gates=verified()
reviews=table('r18-review.csv')
assert len(reviews)==3
for rec in reviews:
    g,=[v for k,v in gates.items() if k[0]==18 and v['ticket']==rec['ticket']]
    assert (rec['result']=='upheld')==(g['eligible']=='True')==bool(rec['speedup'])
for t in rows:
    if t['label'] in subjects or t['scene']=='scanlands':
        k=t['label'] if t['scene']!='scanlands' else 'scanlands'
        g=gates[19,k]
        assert t['detail_ok']==g['detail_ok'] and bool(t['speedup'])==(g['eligible']=='True')
from fresh_timing19 import KEYS
controls=table('reuse-trees.csv')
implementation={row['tree']:row for row in controls}
assert {row['tree'] for row in table('stages.csv')} <= implementation.keys()
requests=table('reuse-requests.csv')
assert len(requests)==sum(1 for s in r.glob('evidence/**/request.json'))
for req in requests:
    assert digest(req['job'])==req['sha']
    raw=load(req['job'])
    assert all(str(raw['flags'].get(k,0))=='0' for k in KEYS)
    if req['policy']=='unit':
        assert req['job'].startswith('evidence/tinyC/') and not req['tree']
        continue
    assert raw['head']==req['tree']
    if req['policy']=='explicit_zero':
        assert all(str(raw['flags'][k])=='0' for k in KEYS)
    else:
        assert implementation[req['tree']]['still_opt_in']=='False'
        assert implementation[req['tree']]['edit_only']=='True'
assert implementation[tree]['still_opt_in']=='False'
test=load('evidence/testFresh/unit.json')
assert not test['report_timing'] and test['test_count']==2 and test['log']==digest('evidence/testFresh/qa/guide-proof.log')
assert not any(row['tree']==test['tree'] for row in requests)
assert len(table('pose-deltas.csv'))==181
assert all(x['changed']=='False' for x in table('linear-display.csv'))
scores=[]
for x in rows:
    if not x['speedup']:
        assert x['disposition']=='unscored'
        continue
    k=x['scene']
    tag=x['label']
    sub='evidence/'+tag+'/'
    assert x['tree']==tree and tickets[tag]['ticket']==x['ticket'] and tickets[tag]['rc']=='0'
    assert x['complete']==x['linear_ok']=='True'
    if k in ['phone','speaker']:
        cap=144 if k=='phone' else 80
        c=load(sub+'cycles/record.json')
        # One external Blender control is captured before comparing both Neo trees.
        # The label is first in the ticket order; verify the actual Blender and bridge.
        request=load(sub+'cycles/request.json')
        tags=load('clock-source.json')
        assert c['clean'] and c['owner']==x['ticket']==request['owner']
        assert c['head']==request['head']==load('builds/aux.json')['tree']==tags['aux']['tree']
        assert request['program']==tags['blender'] and request['command'][0].endswith('/MacOS/Blender')
        assert tags['candidate']['tree']==tree and tags['candidate']['sha256']==tags['aux']['sha256']
        assert tags['candidate']['blob']==tags['aux']['blob']
        assert request['command'][-3].endswith('/'+tags['candidate']['bridge'])
        assert c['row']['version']=='02f0899d78e3' and c['row']['device']=='METAL' and c['row']['denoise_gpu']
        assert near(statistics.median(c['row']['measured_ms']),c['row']['warm_ms'])
        ts=[]
        for seed in (365,2027,7919):
            z=load(sub+f'candidate-{cap}-{seed}/record.json')
            assert z['clean'] and z['head']==tree and z['seed']==seed and z['owner']==c['owner']
            assert z['reference']==c['reference'] and passed(z['linear'],c['linear'])
            exe=load(sub+f'candidate-{cap}-{seed}/request.json')
            assert exe['head']==tree and exe['owner']==x['ticket']
            assert exe['program']==load('builds/candidate.json')['sha256']['gpu_bench']
            assert z['row']['device']=='metal' and z['row']['denoiser']=='oidn-quality-metal'
            ts.append(z['row']['warm_ms'])
            aux=load(sub+f'aux-{cap}-{seed}/record.json')
            ar=load(sub+f'aux-{cap}-{seed}/request.json')
            assert ar['head']==aux['head']==tags['aux']['tree']
            assert aux['reference']==z['reference'] and aux['owner']==ar['owner']==z['owner'] and aux['clean']
            assert ar['program']==load('builds/aux.json')['sha256']['gpu_bench']
            assert aux['row']['avg_spp']<=cap and z['row']['avg_spp']<=cap
        neo=statistics.median(ts)
        cy=c['row']['warm_ms']
    else:
        assert k in ['junk','lone-monk','barcelona-pavilion','racing-car']
        ps=[load(sub+f'quality-{i}.json') for i in (1,2)]
        assert {z['seed'] for z in ps}=={17431,7927}
        assert len({z['reference'] for z in ps})==1
        for z in ps:
            assert z['tree']==tree and z['owner']==x['ticket'] and passed(z['neo'],z['cycles'])
            assert near(statistics.median(z['ms'][1:]),z['warm']) and near(statistics.median(z['cy_ms'][1:]),z['cy_warm'])
        neo=statistics.median(v for z in ps for v in z['ms'][1:])
        cy=statistics.median(v for z in ps for v in z['cy_ms'][1:])
    assert near(neo,x['neo_ms']) and near(cy,x['cycles_ms']) and near(cy/neo,x['speedup'])
    scores.append((k,cy/neo))
assert len(scores)==facts['eligible'] and sum(a>1 for _,a in scores)==facts['faster']
assert facts['internal']==sum(1 for x in rows[:10] if x['speedup'])<10 and facts['geomean'] is None and facts['worst_ratio'] is None
assert not load('temporal.json')['award']
for candidate in table('uniform-windows.csv'):
    assert digest(candidate['file'])==candidate['chart']
assert {k for k,t in scores}=={v['scene'] for v in table('paired.csv') if v['speedup']}
assert all(not x['speedup'] for x in rows if x['scene'] in ['spring','racing-car','perfume','movie','scanlands'])
assert all(0<=float(v['median'])<=12 and int(v['pre'])<16 and float(v['window_cpu'])<=60 for v in table('idle.csv') if v['rc']=='0')
for f in r.glob('*.md'):
    for href in re.findall(r'\]\((?!https?://)([^)]+)\)',f.read_text()):
        assert (r/href).exists(),(f.name,href)
print('R19 validated',len(ledger),'receipts,',len(rows),'scenes,',[(k,round(a,3)) for k,a in scores])
