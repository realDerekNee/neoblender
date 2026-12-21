"""One isolated verification run, comparing the 79a4157b parent and library split both on and off."""
from r1common import *
label,_,=sys.argv[1:]
assert label=='lazyPhone'
space(1250)
start(label)
name=l.name='phone_dark'
l.cycap=256
l.saved=l.from_file(l.o,name)
l.ref_path=l.reference(name)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
l.base=r/label/'library'
lazy_pick('speedFc')
ctrl=l.cycles()
retire(l.base/'cycles'/f'{name}_256spp.f32')
cases=[('original','clock',0),('parentOff','speedFc',0),('lazyOff','lazy',0),('parentOn','speedFc',1),('lazyOn','lazy',1)]
for i,seed in enumerate([365,2027,7919]):
    for tag,stage,active in (cases if i%2==0 else cases[::-1]):
        space(940)
        assert l.timeleft()>22
        lazy_pick(stage)
        flags=dict(NB_ADAPTIVE=.017,NB_STILL_SPECIALIZE=active,NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_WAVEFRONT=1,NB_ADAPTIVE_MIN=1)
        z=l.neo(tag,144,seed,flags)
        sub=l.base/(tag+'-144-'+str(seed))
        info=(sub/'run.log').read_text()
        assert z['reference']==ctrl['reference'] and z['head']==l.head
        assert ('nb: specialized directional BSDF' in info)==bool(active)
        assert 'nb: tracking camera-visible emitters' not in info
        if stage=='lazy':
            assert ('extras=true' in info)==bool(active)
        assert l.digest(sub/f'{name}_144spp.f32')==z['raw'] and l.digest(z['row']['png'])==z['display']
        l.write(dict(tree=l.head,stage=stage,active=active,program=l.digest(l.binary),
                paired=l.passes(z['linear'],ctrl['linear'])),sub/'check.json')
        retire(sub/f'{name}_144spp.f32')
