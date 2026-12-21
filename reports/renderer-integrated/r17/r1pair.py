"""Fresh R1 speaker pairing and independent A/B placebo tests. Measurements only with a complete exclusive lease."""
from r1common import *
import numpy as np
label,_,key=sys.argv[1:]
assert key in ('speaker_light','phone_dark')
if key=='speaker_light':raise SystemExit('Archived. R1 unbounded emitter trace caused Metal recovery on seed 2027.')
space()
start(label)
speaker=key=='speaker_light'
l.name=key
l.cycap=32 if speaker else 256
l.saved=l.from_file(l.o,key)
l.ref_path=l.reference(key)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
l.base=r/label/'batch'
pick('speedR1')
ctrl=stock() if speaker else l.cycles()
def review(folder,z,stage):
    path=folder/(key+'_'+str(z['cap'])+'spp.f32')
    assert l.digest(path)==z['raw'] and z['reference']==ctrl['reference']
    log=(folder/'run.log').read_text()
    check=dict(stage=stage,pass_pair=l.passes(z['linear'],ctrl['linear']),emit=log.count('nb: tracking camera-visible emitters'),special=log.count('nb: specialized directional BSDF'))
    if stage!='cycles':
        assert z['row']['avg_spp'] and check['special']==0 and 'NB_STILL_SPECIALIZE' not in z['flags']
        if speaker:
            assert bool(check['emit'])==(z['tag'] in ('fine','focus','joint48','joint32'))
            if check['emit']:assert z['row']['active'][0][0]==z['flags']['NB_ADAPTIVE_MIN']+16
    l.write(check,folder/'audit.json')
    retire(path)
    if z['tag']!='cycles' and z['seed']!=365:retire(Path(z['row']['png']))
review(l.base/'cycles',ctrl,'cycles')
seeds=[365,2027,7919,10001,10002,10003] if speaker else [365,2027,7919]
for i,s in enumerate(seeds):
    if speaker:
        runs=[('fine','speedR1',32,1),('focus','speedR1',16,1),('bare','tests',1,None),('plain','speedR1',16,0),('joint48','auxR1',32,1),('joint32','auxR1',16,1)]
    else:
        runs=[('baseline','tests',1,None),('before','directional',1,None),('off','emit',1,None),('on','emit',1,1),('r1off','speedR1',1,None),('r1on','speedR1',1,1),('joff','auxR1',1,None),('jon','auxR1',1,1)]
    for tag,stage,n,enabled in (runs if i%2==0 else runs[::-1]):
        space(730)
        assert l.timeleft()>20
        pick(stage)
        cap=(192 if enabled!=None else 80) if speaker else 144
        args=dict(NB_WAVEFRONT=1,NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_ADAPTIVE_MIN=n,NB_ADAPTIVE=(.12 if cap==192 else .03) if speaker else .017)
        if enabled!=None:args['NB_STILL_EMITTER_COVERAGE']=enabled
        z=l.neo(tag,cap,s,args)
        review(l.base/f'{tag}-{cap}-{s}',z,stage)
