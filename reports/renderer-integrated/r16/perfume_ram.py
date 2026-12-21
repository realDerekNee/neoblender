from common16 import *
import numpy as np
label,_,key,*names=sys.argv[1:]
plan={'perfume_glass':(512,240,.006),'phone_dark':(256,144,.017),'speaker_light':(32,80,.03)}
l.cycap,cap,s=plan[key]
assert key=='perfume_glass'
raise SystemExit('Archived for diagnosis. R16 ideal guide 0+50 hung on both batch settings. Do not launch.')
l.name=key
l.saved=l.from_file(l.o,key)
l.ref_path=l.reference(key)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
folder=r/label
assert (w/'ram-input').is_mount()
l.base=w/'ram-input'/label
l.base.mkdir()
assert shutil.disk_usage(l.base).free>2**30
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
    else:retire(Path(rec['row']['png']))
    l.write(out,f/'check.json')
    # Preserve request, log, checks and PNG without billing that copy to either renderer.
    dst=folder/f.name
    dst.mkdir()
    for item in f.iterdir():
        if item==raw:continue
        assert item.is_file() and not item.is_symlink()
        shutil.copyfile(item,dst/item.name)
        assert l.digest(item)==l.digest(dst/item.name)
    assert l.digest(dst/Path(rec['row']['png']).name)==rec['display']
measured(l.base/'cycles')
for name in names:
    bind(name,'gpu_bench')
    for seed in [365,2027,7919]:
        assert l.timeleft()>10+cap*.09
        l.neo(name,cap,seed,dict(NB_ADAPTIVE=s,NB_RENDER_CORE=0,NB_GUIDE_COMPACT=0,NB_CORE_TRACE=0,NB_WAVEFRONT=1,NB_ADAPTIVE_MIN=1))
        measured(l.base/f'{name}-{cap}-{seed}')
