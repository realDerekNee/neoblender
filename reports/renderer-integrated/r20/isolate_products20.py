from common20 import *
import numpy as np
label,mode,key,block=sys.argv[1:]
assert mode=='isolate_products20' and block in ('Scenes','Studio') and key in ('phone_dark','speaker_light')
assert label==key.split('_')[0]+block
names=l.read(r/'product-order.json')[block]
assert names[0]=='aux' and len(names)==len(set(names)) and len(names) in (11,15)
for z in names:
    b=bind(z,'gpu_bench')
    assert b.stat().st_mode & 0o111
assert stages['aux']=='22bb78e2b48de9ff2caa7a69f3f8e50f0a087e8b'
plan={'perfume_glass':(512,320,.003),'phone_dark':(256,144,.017),'speaker_light':(32,80,.03)}
if key=='perfume_glass':raise ValueError('R16 320 compact ideal guide hung. Quarantined.')
l.cycap,cap,s=plan[key]
scratch=start(label)
l.name=key
l.saved=l.from_file(l.o,key)
l.ref_path=l.reference(key)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
l.base=scratch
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
    l.write(out,f/'check.json')
    retire(raw)
measured(l.base/'cycles')
for name in names:
    if name!=names[0]:time.sleep(1)
    stage='candidate' if name in ('sparse','compact') else name
    bind(stage,'gpu_bench')
    for seed in [365,2027,7919]:
        assert l.timeleft()>30 and shutil.disk_usage(scratch).free>8*2**30
        flags=dict(NB_ADAPTIVE=s,NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_WAVEFRONT=1,NB_ADAPTIVE_MIN=1)
        if name=='sparse':flags.update(NB_STILL_SPARSE=1)
        if name=='compact':flags.update(NB_STILL_SPARSE=1,NB_STILL_LOBE_LIMIT=1)
        l.neo(name,cap,seed,flags)
        assert str(l.read(l.base/f'{name}-{cap}-{seed}'/'request.json')['flags']['NB_STILL_EXACT_GUIDES'])=='0'
        measured(l.base/f'{name}-{cap}-{seed}')
