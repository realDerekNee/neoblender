"""Audit the FIFO intervals and verify only selected scored artifacts. Run from nb-integrated-r4."""
from pathlib import Path
import hashlib,json,csv,sys,statistics,subprocess as sp,os,math,re
from datetime import datetime
sys.path[:0]=['bench/integrated','bench/core']
from scene_profile import settings,flag,from_file,require_effective,require_saved,require_parts
from product_controls import check
from stills import digest
from summary import energy_passes
from quiet import discard_reason
o=Path(__file__).resolve().parent
head=(o/'revision.txt').read_text().strip()
def read(f):return json.loads(Path(f).read_text())
def records(f):return list(csv.DictReader(f.open())) if f.exists() else []
def write(f,rows):
    if rows:
        with (o/f).open('w') as fp:
            w=csv.DictWriter(fp,fieldnames=dict.fromkeys(k for k in rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
requests={};takes={};rows=[];stamps={};official=[]
for line in (o/'queue.log').read_text().splitlines():
    args=line.split()
    t=datetime.strptime(' '.join(args[:4]+args[5:6]),'%a %b %d %H:%M:%S %Y')
    kind,key=args[6:8]
    if kind=='REQUEST':requests[key]=t
    if kind=='TAKE':takes[key]=(t,args[8])
    if kind=='END':
        start,pid=takes[key];assert args[8]==pid
        stamps[pid]=(start,t)
        rows.append(dict(label=key,pid=pid,queued=requests[key].isoformat(),acquire=start.isoformat(),release=t.isoformat(),wait_s=(start-requests[key]).total_seconds(),held_s=(t-start).total_seconds(),exit=''))
    if kind=='RETURN' and key in takes:
        assert rows[-1]['label']==key
        rows[-1]['exit']=args[8]
for l in Path('../../.gpu-queue/log.txt').read_text().splitlines():
    match=re.search(r'\bpid (\d+)\s',l)
    if match and 'nb-integrated-r4' in l and match[1] in stamps and 'start' in l and l.startswith('2026-12-20 '):
        if 'start12.sh' in l or 'start8-12.sh' in l: official.append(l)
(o/'leases.txt').write_text('\n'.join(official)+'\n')
for t in rows:
    assert 0<=t['held_s']<570
    t['fifo_verified']=all(any(re.search(r'\b'+tag+r'\s+nb-integrated-r4\s+pid '+t['pid']+r'\s',l) for l in official) for tag in ('take','free'))
    assert t['fifo_verified'],t
write('queue.csv',rows)
print('receipts',len(rows),sum(r['wait_s'] for r in rows),'wait',sum(r['held_s'] for r in rows),'held')
proof=[]
def log(f):
    x=f.read_text(errors='replace')
    a=re.findall(r'([0-9T:-]{19}) lock (\d+) ',x); b=re.findall(r'([0-9T:-]{19}) end (\d+) ([-0-9]+)',x)
    assert len(a)==len(b)==1 and a[0][1]==b[0][1] and b[0][2]=='0',f
    holder=a[0][1];start,stop=stamps[holder]
    assert start<=datetime.fromisoformat(a[0][0])<=datetime.fromisoformat(b[0][0])<=stop,f
    assert not discard_reason(x) and not re.search(r'(?m)^DISCARD |GPU Hang|CPU fallback|retrying|unverified Blender',x,re.I),f
    proof.append(dict(log=str(f.relative_to(o)),pid=holder,begin=a[0][0],end=b[0][0],sha256=digest(f)))
    return x
for f in sorted((o/'stills').glob('*/result.json')):
    t=read(f);r=t['row'];s=r['scene']
    assert head==t['head'] and digest(r['png'])==t['png_sha256'] and r['device'].lower()=='metal' and r['warm_ms']>0
    assert digest(t['command'][0])==t['binary_sha256']
    src=from_file(o,s)
    rf=o/'reference/water/ref.png' if s=='water' else o/'references'/s/'common.png'
    assert digest(rf)==t['ref_sha256']
    logs=sorted(f.parent.glob('trial*.log'))
    assert logs
    for prior in logs[:-1]:assert ' lock ' not in prior.read_text(),prior
    text=log(logs[-1])
    if not t['flags']:
        check(r['transport'],src)
        assert len(r['transport']['metal'])==1 and 'Apple M4 Pro' in r['transport']['metal'][0]
    else:
        assert t['flags']['NB_SCENE_TRANSPORT']==flag(src) and t['flags']['NB_PHYSICS_REFERENCE']==0
        require_effective(text,src)
        assert r['denoiser']=='oidn-quality-metal'
for f in (o/'references').glob('*/receipt.json'):
    t=read(f);assert t['head']==head and len(set(t['offsets']))==16 and len(t['chunks'])==16
    assert t['args']['spp']==8192 and t['args']['chunk']==512
    assert t['row']['adaptive']==False and t['row']['denoiser']=='NONE'
    assert sorted(t['chunks'])==[f'chunk_{j:06d}_512.exr' for j in sorted(t['offsets'])]
    assert all(a>=0 and b==a+512 and a%1024==0 for a,b in zip(t['offsets'][::2],t['offsets'][1::2]))
    assert digest(f.parent/'common.png')==t['png']
    assert digest(f.parent/'common.npy')==t['linear']
    for x,key in enumerate(sorted(t['chunks'])):
        assert t['chunks'][key]==digest(f.parent/'chunks'/key)
    for k in t['offsets'][::2]:
        g=f.parent/f'part-{k:05}'
        assert not g.with_suffix('.rejected').exists() and read(g.with_suffix('.json'))['head']==head
        log(g.with_suffix('.log'))
    log(f.parent/'combine.log')
if (o/'reference/water/receipt.json').exists():
    f=o/'reference/water';assert read(f/'receipt.json')['head']==head
    for stage in ('chunk0','chunk2048','chunk4096','chunk6144','combine'):
        t=read(f/(stage+'.json'))
        assert t['seed']==117 and t['transport']['seed']==117
        log(f/(stage+'.log'))
timing=[]
for s in ('monster','classroom'):
    f=o/'production'/s
    b=Path('target/production')/s/'int12'
    if not (f/'cycles_512r.json').exists():continue
    saved=from_file(o,s);ref=read(f/'cycles_512r.json')
    assert ref['head']==head
    require_parts(saved,b,ref)
    for k in range(4):
        t=read(f/f'cycles_512r.p{k}.json');require_saved(saved,t)
        assert digest(b/f'cycles_512r.{k}.linear')==t['linear_sha256']
        log(f/f'cycles_512r.p{k}.log')
    for p in [f/'cycles_32.json',*sorted(f.glob('neo_[0-9]*.json'))]:
        if not p.exists():continue
        t=read(p);require_saved(saved,ref,t)
        assert t['seeds']==[42]*3 and 42 not in ref['seeds'] and digest(p.with_suffix('.png'))==t['png_sha256']
        assert (t['device']=='metal' and t['denoiser']=='oidn-quality-metal') if p.stem.startswith('neo_') else 'Apple M4 Pro' in str(t['device'])
        log(p.with_suffix('.log'))
        def warm(k):return statistics.median(t[k][1:])/1000 if k in t else ''
        timing.append(dict(scene=s,trial=p.stem,device=t['device'],profile=t['profile'],controls=t['controls'],path_limits=t['path_limits'],width=t['width'],height=t['height'],seeds=t['seeds'],ref_spp=512,cold_s=t['ms'][0]/1000,warm_s=warm('ms'),trace_s=warm('trace_ms'),denoise_s=warm('denoise_ms')))
write('production-timing.csv',timing)
for t in records(o/'linear/energy.csv'):
    name=t['scene'];tag=t['trial']
    assert t['head']==head and t['NB_PHYSICS_REFERENCE']=='0'
    raw=Path('.integrate/r12-cross/linear')/(tag+'.f32')
    assert digest(raw)==t['linear_sha256']
    x=log(o/'linear'/(tag+'.log'))
    if name not in ('monster','classroom'):require_effective(x,from_file(o,name))
    if not energy_passes(t):print('energy miss',tag)
if (o/'volume/score.json').exists():
    for i in range(8): log(o/'volume'/f'cy-{i}.log')
    log(o/'volume/native.log')
write('accepted-logs.csv',proof)
print(len(proof),'verified processes',len(timing),'real rows')
