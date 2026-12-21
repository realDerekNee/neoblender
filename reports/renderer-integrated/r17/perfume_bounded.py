"""Last independent lease, full frame with bounded ideal guides only. No automatic visual pass."""
from r1common import *
from receipts17 import good
import numpy as np
label,_,=sys.argv[1:]
space(820)
key='perfume_glass'
evidence=l.read(r/'guide-small.json')
assert len(evidence)==12 and len({z['owner'] for z in evidence})==1 and good[evidence[0]['owner']]=='guideTiny'
for lvl in ('api','shader'):
    for lanes in (0,4):
        trial=[t for t in evidence if t['level']==lvl and t['lanes']==lanes]
        assert [t['stage'] for t in trial]==['emit','speedR1','auxR1']
        assert len({t['digest'] for t in trial})==1
assert 'guideDrain' in good.values()
assert all((r/'qa'/('r1-'+x+'.ok')).exists() for x in ('drain','python'))
assert 'bounded_guide_tiles_cover_every_lane_once ... ok' in (r/'qa/r1-clean-workspace.log').read_text()
pick('auxR1')
assert all(t['tree']==l.head and t['program']==l.digest(l.binary) for t in evidence if t['stage']=='auxR1')
guard=(ram/'auxR1/src/crates/neoblender-render/src/metal_pt.rs').read_text()
assert 'const GUIDE_WORK: u32 = 65_536;' in guard and 'var("GUIDE_BOUNDED").as_deref() == Ok("1")' in guard
assert 'passes.submitted_guide(' in guard and 'GUIDE_WORK / samples.max(lanes).max(1)' in guard
start(label)
l.name=key
l.cycap=512
l.saved=l.from_file(l.o,key)
l.ref_path=l.reference(key)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
l.base=r/label/'batch'
ctrl=l.cycles()
def review(folder,z):
    path=folder/(key+'_'+str(z['cap'])+'spp.f32')
    assert l.digest(path)==z['raw'] and z['reference']==ctrl['reference']
    log=(folder/'run.log').read_text()
    a=dict(stage='auxR1',pass_pair=l.passes(z['linear'],ctrl['linear']),emit=log.count('nb: tracking camera-visible emitters'),special=log.count('nb: specialized directional BSDF'))
    if z['tag']!='cycles':
        assert not a['special'] and not a['emit'] and z['flags']['NB_GUIDE_BOUNDED']==1
        assert log.count('nb: bounded guides samples=8 lanes=4 inflight=1')==4
        assert log.count('nb: guide commands=120 pixel_cap=8192 ')==4
        assert 'ideal guide 0+50 ' not in log
    arr=l.load(path,l.ref.shape)
    disp=l.load(z['row']['png'],l.disp.shape)
    for name,(x,y,u,v) in dict(inside=(619,393,678,462),edge=(710,304,775,475),reflection=(495,525,785,720)).items():
        region=arr[y:v,x:u]
        cropped=l.ref[y:v,x:u]
        a[name]=dict(bounds=[x,y,u,v],bias=100*float(region.mean()/cropped.mean()-1),
            rmse=float(np.square(region-cropped).mean()**.5),mae=255*float(np.abs(disp[y:v,x:u]-l.disp[y:v,x:u]).mean()))
    l.write(a,folder/'audit.json')
    retire(path)
review(l.base/'cycles',ctrl)
for seed in [365,2027,7919]:
    space(750)
    assert l.timeleft()>54
    args=dict(NB_WAVEFRONT=1,NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_ADAPTIVE_MIN=1,NB_ADAPTIVE=.003,
              NB_GUIDE_BOUNDED=1,NB_GUIDE_COMPACT=4)
    z=l.neo('bounded',320,seed,args)
    review(l.base/f'bounded-320-{seed}',z)
