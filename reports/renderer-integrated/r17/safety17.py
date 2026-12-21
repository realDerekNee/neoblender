"""Independent opt-in safety evaluation, with no separate specular guide commands."""
from common17 import *
import numpy as np
label,_,key,*names=sys.argv[1:]
plan={'perfume_glass':(512,320,.003),'phone_dark':(256,144,.017),'speaker_light':(32,80,.03)}
assert names and set(names)<=set(stages)
l.cycap,cap,s=plan[key]
start(label)
l.name=key
l.saved=l.from_file(l.o,key)
l.ref_path=l.reference(key)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
l.base=r/label
bind(names[0],'gpu_bench')
ctrl=l.cycles()
def measured(f):
    rec=l.read(f/'record.json')
    raw=f/(key+'_'+str(rec['cap'])+'spp.f32')
    assert l.digest(raw)==rec['raw'] and rec['reference']==ctrl['reference']
    out=dict(pass_noise_bias=l.passes(rec['linear'],ctrl['linear']),seed=rec['seed'],warm=rec['row']['warm_ms'])
    if key=='perfume_glass':
        a=l.load(raw,l.ref.shape)
        g=l.load(rec['row']['png'],l.disp.shape)
        for k,(x,y,u,v) in dict(dark=(619,393,678,462),right=(710,304,775,475),reflection=(495,525,785,720)).items():
            out[k]=dict(bias=100*(a[y:v,x:u].mean()/l.ref[y:v,x:u].mean()-1),mae=255*np.abs(g[y:v,x:u]-l.disp[y:v,x:u]).mean())
        if rec['tag'] not in ('base','cycles','aux','transmission'):retire(Path(rec['row']['png']))
    elif rec['tag'] not in ('base','cycles','aux','emit','directional'):retire(Path(rec['row']['png']))
    l.write(out,f/'check.json')
    if rec['tag'] not in ('base','cycles','aux'):retire(raw)
measured(l.base/'cycles')
for name in names:
    bind(name,'gpu_bench')
    for seed in [365,2027,7919]:
        assert l.timeleft()>10+cap*.09
        l.neo(name,cap,seed,dict(NB_GUIDE_MODE="integrated",NB_ADAPTIVE=s,NB_STILL_SPECIALIZE=int(name not in ("base","transmission","tests","clock")),NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_WAVEFRONT=1,NB_ADAPTIVE_MIN=1))
        f=l.base/f'{name}-{cap}-{seed}'
        assert 'ideal guide 0+' not in (f/'run.log').read_text()
        measured(f)
