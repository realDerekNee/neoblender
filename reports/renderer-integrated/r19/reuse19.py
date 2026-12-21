"""Read-only Git provenance, including both prefixes, for the historical and isolated binaries."""
from edit19 import *
from fresh_timing19 import fresh,KEYS
import json,collections
def load(f):return json.loads(f.read_bytes())
def table(name,rows):
    with (r/name).open('w') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        c.writeheader();c.writerows(rows)
records=list(csv.DictReader((r/'stages.csv').open()))
trees={z['tree']:z['name'] for z in records}
assert len(trees)==len(records)
tip=git('rev-parse','e07d71f8').decode().strip()
parent=git('rev-parse',tip+'^').decode().strip()
assert parent==next(z['sha'] for z in csv.DictReader((r/'branches.csv').open()) if z['branch']=='explore/lagging-speed')
def src(t,s):return git('show',t+':crates/neoblender-render/src/'+s+'.rs').decode()
def audit(k,t):
    oidn=src(t,'oidn')
    pt=src(t,'pathtracer')
    feature='STILL_EXACT_GUIDES' in oidn
    assert oidn.count('let reuse =')==1 and oidn.count('policy == OidnDevice::Edit')==1
    assert '!matches!(output, Output::Still | Output::TemporalKey)' in pt
    assert pt.count('OidnDevice::Edit')==1
    if feature:
        assert 'envvar::var("STILL_EXACT_GUIDES").as_deref() == Ok("1")' in oidn
        assert 'retain_guides(key, edit, opt_in)' in oidn
        assert 'metal_still && key.2 == 6' in oidn and 'd.kind == "metal"' in oidn
    else:
        assert '.filter(|_| edit && key.3 == Guides::Prefilter' in oidn
    assert feature==(k in ('exactOff','e07d71f8','speed-late','speed-close')),(k,feature)
    return dict(stage=k,tree=t,oidn_sha=hashlib.sha256(oidn.encode()).hexdigest(),
                pathtracer_sha=hashlib.sha256(pt.encode()).hexdigest(),still_opt_in=feature,edit_only=not feature)
checks=[audit(z['name'],z['tree']) for z in records]
for key,rev in [('e07d71f8',tip),('speed-late','9186ce65'),('scenes-late','f3d4cd6f'),('studio-late','aed8f560'),('speed-close','06926bca'),('scenes-close','e6d29c43'),('studio-close','3f66edd5')]:
    checks.append(audit(key,git('rev-parse',rev).decode().strip()))
by_tree={z['tree']:z for z in checks}
reqs=[]
scored_drivers={'phonePair','speakerPair','junkC'}
for f in sorted((r/'evidence').glob('**/request.json')):
    z=load(f)
    label=f.relative_to(r/'evidence').parts[0]
    t=z.get('head','')
    args=z.get('command',z.get('args'))
    flags=z.get('flags',{})
    fresh(flags)
    assert not any('STILL_EXACT_GUIDES=1' in str(v) for v in args)
    if not t:
        assert label=='tinyC' and 'review' in f.parts
        kind='unit'
    else:
        assert t in trees,t
        explicit=all(str(flags.get(k))=='0' for k in KEYS)
        if by_tree[t]['still_opt_in']:assert explicit
        kind='explicit_zero' if explicit else 'no_still_reuse_implementation'
        if label in scored_drivers:assert not by_tree[t]['still_opt_in']
    if Path(args[0]).name=='gpu_bench':assert args[1]=='still' and flags['NB_OIDN_DEVICE']=='metal'
    reqs.append(dict(job=str(f.relative_to(r)),tree=t,bin=Path(args[0]).name,policy=kind,
                 nb=flags.get(KEYS[0],'unset'),hb=flags.get(KEYS[1],'unset'),sha=hashlib.sha256(f.read_bytes()).hexdigest()))
for label in scored_drivers:assert any(z['job'].startswith('evidence/'+label+'/') for z in reqs)
for t in checks:
    if t['stage']=='exactOff':assert sum(z['tree']==t['tree'] for z in reqs)==0
for name in ('phonePair','speakerPair'):
    for stage in ['aux','emitter','compiler','candidate']:
        assert len([z for z in reqs if z['job'].startswith('evidence/'+name+'/') and z['bin']=='gpu_bench' and trees[z['tree']]==stage])==3
unit=load(r/'evidence/testFresh/unit.json')
assert unit['stage']=='exactOff' and not unit['report_timing'] and unit['test_count']==2
assert unit['log']==hashlib.sha256((r/'evidence/testFresh/qa/guide-proof.log').read_bytes()).hexdigest()
assert (w/'lane19.py').read_bytes()==(r/'lane19.py').read_bytes()
assert "not k.startswith(('NB_','HB_'" in (r/'lane19.py').read_text()
table('reuse-trees.csv',checks);table('reuse-requests.csv',reqs)
print('trees',len(checks),'requests',len(reqs),'tallies',collections.Counter(z['policy'] for z in reqs))
