"""Offline verification of the exported R4 tables, with no GPU work. Optional local film check."""
from collections import defaultdict
from pathlib import Path
from statistics import median
from math import exp,log,isclose
import csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parent
def rows(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def close(a,b):
    assert isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-8),(a,b)
def check_gate(x,c):
    return float(x['noise_pct'])<=float(c['noise_pct']) and all(
        abs(float(r['bias_pct']))<=2 and float(r['worst_pct'])<=3 for r in (x,c))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def films(base,group):
    import numpy as np
    code=group[0]['code']
    name=dict(p='perfume_glass-small',s='speaker_light',h='phone_dark',c='classroom',m='monster',w='water')[code]
    path=base/(name+'.npy')
    assert digest(path)==group[0]['reference_sha']
    ref=np.load(path,allow_pickle=False).astype(float)
    assert np.isfinite(ref).all()
    for row in group:
        at=base/row['batch']/code/row['run']
        path,=[p for p in at.iterdir() if p.suffix in ('.rgb','.f32')]
        assert digest(path)==row['linear_sha']
        im=np.fromfile(path,dtype='<f4').reshape(ref.shape)
        assert np.isfinite(im).all()
        err=im-ref
        avg=err.mean((0,1))
        close(row['noise_pct'],100*np.sqrt(np.mean((err-avg)**2)/np.mean(ref**2)))
        close(row['bias_pct'],100*err.mean()/ref.mean())
        close(row['worst_pct'],100*np.max(np.abs(avg/ref.mean((0,1)))))
SPEAKER_BUILDS={
    'kernel4': ('r3d','r4z','r4k'),
    'holdkernel': ('r3d','r4z','r4k'),
    'short4': ('r3d','r4z','r4k','r4r','r4n','r4e'),
    'cost4': ('r3d','r4k','r4i','r4m'),
}
def speaker_run(row,base):
    """Check each measured call against both the request and the effective settings."""
    cycle=row['arm']=='Cycles'
    assert row['code']=='s' and len(json.loads(row['series']))==3
    if cycle:
        assert row['cap']=='32' and row['program']=='Blender'
    else:
        program=SPEAKER_BUILDS[row['batch']][ord(row['arm'])-ord('A')]
        assert row['program']==program
        want=json.loads((ROOT/'opaque-flags.json').read_text())
        want['SEED']=int(row['seed'])
        if program=='r3d':del want['NB_STILL_OPAQUE_LOBES']
        else:assert row['lobe']=='3'
        if program=='r4r':want['NB_STILL_OPAQUE_RECT']=1
        assert json.loads(row['flags'])==want
    if not base:return
    folder=base/row['batch']/row['code']/row['run']
    request=json.loads((folder/'request.json').read_text())
    stats=json.loads((folder/'stats.json').read_text())
    assert request['sha']==row['binary_sha'] and request['owner']==stats['owner']==row['ticket'].split('-')[0]
    assert stats['ticket']==row['ticket'] and stats['output']==row['linear_sha'] and stats['ref']==row['reference_sha']
    assert stats['mode']=='still' and [stats['w'],stats['h']]==[1280,720]
    assert stats['spp']==int(row['cap']) and stats['seed']==int(row['seed'])
    close(stats['first_ms'],row['first_ms'])
    close(stats['warm_ms'],row['wall_ms'])
    if cycle:
        config=json.loads(request['args'][-1])
        assert config['direct_wall'] and config['capture_linear'] and config['runs']==4
        assert stats['device']=='METAL' and stats['timer']=='render_call'
        assert stats['denoiser']=='OPENIMAGEDENOISE' and stats['denoise_gpu'] and stats['adaptive']
        assert stats['measured_ms']==json.loads(row['series'])
        return
    assert request['args'][3:7]==['1280','720','80','4']
    assert stats['device']=='metal' and stats['denoise'] and stats['denoiser']=='oidn-quality-metal'
    assert stats['hot']['ms']==json.loads(row['series']) and stats['adaptive']==.03
    assert stats['active']==json.loads(row['active'])
    for stage in ('trace','denoise'):
        close(median(stats['hot'][stage]),row[stage+'_ms'])
    control=json.loads((folder.parent/'cy-0'/'stats.json').read_text())['transport']
    values=request['flags']['NB_SCENE_TRANSPORT']
    assert list(map(float,values.split(',')))==control['controls']+control['depth']
    log=(folder/'log').read_text()
    assert ('NB_SCENE_EFFECTIVE '+values) in log.splitlines()
    assert log.count('batch 4, adapt 0.150')==log.count('oidn[metal]: execute')==4
    assert log.count('cache_hit true')==3 and log.count('cache_hit false')==1
    for spp,alive,size in stats['active']:
        assert log.splitlines().count(f'nb: active {alive}/{size} after {spp}')==4
    if program=='r4r':
        assert log.count('nb: fixed local entries 5 projected false')==4

def check_run(row,base=None):
    if row['batch'] in SPEAKER_BUILDS:speaker_run(row,base)
    if row['arm']=='Cycles':
        if base:
            log=(base/row['batch']/row['code']/row['run']/'log').read_text()
            assert all(x not in log for x in ('Cannot find lib','Unable to open','No such file'))
        return
    opts=json.loads(row['flags'])
    code=row['code']
    assert row['emitter']=='False' and row['batch'] not in ('change','lights')
    assert row['ticket']!='79268-0'
    assert opts['NB_STILL_EXACT_GUIDES']==0 and opts['NB_OIDN_PREFILTER']=='accurate'
    assert int(row['guide_hits'])==int(row['guide_misses'])==0
    assert not opts.get('NB_STILL_EMITTER_COVERAGE')
    assert opts.get('NB_DENOISER')=='quality' and opts.get('NB_OIDN_DEVICE')=='metal'
    assert opts.get('NB_RENDER_CORE')==0 and opts.get('NB_PHYSICS_REFERENCE')==0
    if code in 'pshw':
        assert opts.get('DENOISE')==1 and opts.get('BENCH_REQUIRE_GPU')==1
        active=json.loads(row['active'])
        if active:
            assert all(l[0]<r[0] and l[1]>=r[1] and l[2]==r[2] for l,r in zip(active,active[1:]))
            assert active[0][2]==(640*360 if code in 'pw' else 1280*720)
            assert active[-1][0]<int(row['cap'])
            spp=active[0][0]+sum((r[0]-l[0])*l[1]/l[2] for l,r in zip(active,active[1:]+[[int(row['cap'])]]))
            close(row['avg_spp'],spp)
    if code=='s':
        assert int(row['seed']) in ((1709,8867,3209) if row['batch'].startswith('hold') else (365,2027,7919))
        assert int(row['cap'])==80 and opts['NB_ADAPTIVE']==.03
        if row['program']=='r4k' and row['batch'] in ('kernel4','holdkernel'):
            common=json.loads((ROOT/'opaque-flags.json').read_text())
            assert opts==dict(common,SEED=int(row['seed']))
        if row['batch'] in ('kernel4','holdkernel','rect4','short4','late4','holdshort','plain4','holdplain','holdrect','cost4','holdcost'):
            assert not opts.get('NB_STILL_PRECISION')
            assert [a[0] for a in active]==[16,32,48,64] and row['compact']=='False'
            assert bool(opts.get('NB_STILL_OPAQUE_LOBES'))==(row['arm']!='A')
            assert not opts.get('NB_STILL_OIDN_BATCH')
        assert not any(k.startswith('NB_STILL_EMITTER') for k in opts)
    if code=='h':
        assert int(row['cap'])==144 and opts['NB_ADAPTIVE']==.017
    if code in 'pw':
        seeds={'p':((1709,8867,3209) if row['batch'].startswith('hold') else (73,389,607)),'w':(171,353,517)}
        assert int(row['seed']) in seeds[code]
        assert opts['NB_GUIDE_BOUNDED']==1 and opts['NB_GUIDE_COMPACT']==4
        assert opts['NB_STILL_LOBE_LIMIT']==1 and row['lobe']
        if opts.get('NB_STILL_RESERVE'):
            assert row['reserve']=='True'
            assert opts['NB_STILL_RESERVE_FROM']==(320 if code=='p' else 256)
        if opts.get('NB_STILL_THIN'):
            assert row['batch'] in ('refresh','holdrefresh')
            assert active[-2][0]==320 and active[-1][0]==(640 if opts['NB_STILL_THIN']=='early' else 1280)
        if opts.get('NB_STILL_GLASS_DETAIL'):
            assert row['detail']=='True'
    if opts.get('NB_STILL_SCENE_BLOCKS'):
        assert row['batch'] in ('scan4','blocks4') and code=='c' and row['arm']=='C'
    if opts.get('NB_STILL_SPARSE'):
        assert row['sparse']=='True'
    calls=len(json.loads(row['series']))+1
    assert int(row['oidn_frames'])==calls, row['run']
    assert int(row['ordered_calls'])==(calls if opts.get('NB_STILL_OIDN_BATCH') else 0)
    if opts.get('NB_STILL_OPAQUE_LOBES'):
        assert int(row['lobe']) in (1,2,3)
    if opts.get('NB_STILL_PRECISION'):
        assert row['compact']=='False' and [a[0] for a in active]==[16,32,48,64]
    if base:
        folder=base/row['batch']/code/row['run']
        request=json.loads((folder/'request.json').read_text())
        log=(folder/'log').read_text()
        if code=='s' and opts.get('NB_STILL_OPAQUE_RECT'):
            assert log.count('nb: fixed local entries ')==calls==log.count(' projected false')
        if opts.get('NB_STILL_PRECISION'):
            assert log.count('nb: dense opaque precision '+opts['NB_STILL_PRECISION'])==calls
        assert 'reuse=true' not in log and 'tracking camera-visible emitters' not in log
        if opts.get('NB_STILL_OPAQUE_LOBES'):
            assert log.count('nb: packed directional lobe limit='+str(row['lobe']))==calls
        if row['batch'] in ('blocks4','scan4'):
            assert log.count('nb: parallel still geometry scan')==(calls if opts.get('NB_STILL_SCENE_BLOCKS') else 0)
        if row['program'].startswith('trial') and code=='c':
            assert json.loads((folder/'stats.json').read_text())['raw']['seeds']==[17513,17472,17431]
        assert {k:v for k,v in request['flags'].items() if k not in {'NB_SCENE_TRANSPORT','NB_DUMP_AOV'}}==opts
        if code in 'pw':
            assert list(map(int,request['args'][3:5]))==[640,360]
        if row['batch']=='grid':
            assert 'lab: fused tile '+opts['NB_STILL_TILE']+' ' in (folder/'log').read_text()
        if row['program'].startswith('trial') and code=='h':
            wanted=[int(row['seed'])+41*i for i in range(3,-1,-1)]
            assert [int(l.split('=')[1]) for l in (folder/'log').read_text().splitlines()
                    if l.startswith('LAB frame seed=')]==wanted

def main(base=None):
    leases={x['ticket']:x for x in rows('leases')}
    assert all(0<float(l['held_seconds'])<600 for l in leases.values())
    sets=defaultdict(list)
    for f in rows('frames'):sets[f['ticket']].append(f)
    assert set(sets)=={t for t,l in leases.items() if l['scored']=='True'}
    seen=set()
    for ticket,group in sets.items():
        lease=leases[ticket]
        assert lease['outcome']=='accepted'
        assert lease['worker_receipt']=='exit 0 during [] end []'
        for field in ['other_start','other_during','other_end']:assert json.loads(lease[field])==[]
        assert len({(z['reference_sha'],z['batch'],z['code']) for z in group})==1
        c,=[z for z in group if z['arm']=='Cycles']
        neo=sorted([z for z in group if z['arm']!='Cycles'],key=lambda v:int(v['run'][1:3]))
        assert [int(z['run'][1:3]) for z in neo]==list(range(len(neo)))
        sides=sorted(set(z['arm'] for z in neo))
        times=len(neo)//(2*len(sides))
        assert times>=2 and [z['arm'] for z in neo]==sides*times+sides[::-1]*times
        for f in group:
            check_run(f,base)
            wall=json.loads(f['series'])
            assert min(wall)>0 and len(f['linear_sha'])==64
            close(wall[-1],f['last_wall_ms'])
            close(max(wall) if f['code']=='w' else median(wall),f['wall_ms'])
            assert check_gate(f,c)==(f['passes']=='True')
        if base:films(base,group)
        for ia,a in enumerate(sides[:-1]):
            for b in sides[ia+1:]:
                seen.add((ticket,a+b))
                summary,=[x for x in rows('pairs') if x['ticket']==ticket and x['arms']==a+b]
                x,y=[[z for z in neo if z['arm']==side] for side in (a,b)]
                assert len(x)==len(y)==int(summary['count']) and [z['seed'] for z in x]==[z['seed'] for z in y]
                assert all(check_gate(z,c) for z in y)==(summary['passes_B']=='True')
                assert sum(u['linear_sha']==v['linear_sha'] for u,v in zip(x,y))==int(summary['same'])
                for key,name in [('wall_ms','warm_ms'),('trace_ms','trace_ms'),('denoise_ms','denoise_ms')]:
                    ratios=[float(v[key])/float(u[key]) for u,v in zip(x,y)]
                    close(summary[name+'_median_pct'],100*(median(ratios)-1))
                    for sub,rs in [('forward',ratios[:times]),('reverse',ratios[times:]),('geo',ratios)]:
                        close(summary[name+'_'+sub+'_pct'],100*(exp(sum(map(log,rs))/len(rs))-1))
    assert len(seen)==len(rows('pairs'))
    print(len(sets),'tickets,',sum(map(len,sets.values())),'timed outputs,',len(seen),'contrasts verified')
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
