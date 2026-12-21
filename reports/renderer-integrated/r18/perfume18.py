"""Final full-size bounded guide on its own lease."""
from common18 import *
import numpy as np
from guides18 import validate
label,_,stage=sys.argv[1:]
out=start(label)
bind(stage,'gpu_bench')
validate(stage)
key='perfume_glass'
l.name=key
l.cycap=512
l.saved=l.from_file(l.o,key)
l.ref_path=l.reference(key)
l.ref=l.load(l.ref_path/'common.npy')
l.disp=l.load(l.ref_path/'common.png')
l.base=out/'batch'
ctrl=l.cycles()
def review(folder,z):
    path=folder/(key+'_'+str(z['cap'])+'spp.f32')
    assert l.digest(path)==z['raw'] and z['reference']==ctrl['reference']
    log=(folder/'run.log').read_text()
    a=dict(stage=stage,pass_pair=l.passes(z['linear'],ctrl['linear']),emit=log.count('nb: tracking camera-visible emitters'),special=log.count('nb: specialized directional BSDF'))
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
    assert shutil.disk_usage(out).free>6*2**30
    assert l.timeleft()>54
    args=dict(NB_WAVEFRONT=1,NB_RENDER_CORE=0,NB_CORE_TRACE=0,NB_ADAPTIVE_MIN=1,NB_ADAPTIVE=.003,
              NB_GUIDE_BOUNDED=1,NB_GUIDE_COMPACT=4)
    z=l.neo('bounded',320,seed,args)
    review(l.base/f'bounded-320-{seed}',z)
# Non-timed, post-pair diagnostic only; do not disturb resident samples in the timed records.
if l.timeleft()>56:
    target=out/'pre-filter'
    source=l.report/'round1/scenes'/f'{key}.nb'
    trial=l.read(l.base/'bounded-320-365/record.json')
    assert l.digest(source)==trial['input']
    flags=dict(trial['flags'],NB_DUMP_AOV=str(target/'raw'))
    l.policy.validate_product(flags,1280,720,320,365)
    q=l.launch(target,[l.binary,'still',source,1280,720,320,1,target],flags)
    l.require_effective(q.stderr,l.saved)
    assert q.stderr.count('nb: bounded guides samples=8 lanes=4 inflight=1')==1
    assert 'oidn-quality-metal' in q.stdout
    f=target/'raw.aov'
    post=target/(key+'_320spp.f32')
    if f.is_file():
        import struct
        assert f.stat().st_size==8+1280*720*36
        with f.open('rb') as fp:assert struct.unpack('<II',fp.read(8))==(1280,720)
        raw=np.fromfile(f,'<f4',offset=8).reshape(3,720,1280,3)
        assert np.isfinite(raw).all()
        final=l.load(post,l.ref.shape)
        temp=dict(owner=l.owner,seed=365,only_diagnostic=True,pre=l.digest(f),post=l.digest(post),
            matched_timed_raw=l.digest(post)==trial['raw'],target=trial['reference'],tree=l.head,regions=[])
        for name,(x,y,u,v) in dict(inside=(619,393,678,462),edge=(710,304,775,475),reflection=(495,525,785,720),
                        top=(495,525,785,570),left=(495,570,550,720),center=(550,570,710,720),right=(710,570,785,720)).items():
            for tag,img in [('before',raw[0]),('after',final),('truth',l.ref)]:
                a=img[y:v,x:u].astype(np.float64)
                ref=l.ref[y:v,x:u]
                diff=a-ref
                grad=np.diff(a.mean(axis=2),axis=1)
                temp['regions'].append(dict(region=name,stage=tag,rmse=float(np.square(diff).mean()**.5),
                    bias=float(100*diff.mean()/ref.mean()),edge95=float(np.percentile(np.abs(grad),95)),edge99=float(np.percentile(np.abs(grad),99))))
        l.write(temp,out/'pre-filter.json')
        with (out/'buffers.csv').open('a') as fp:csv.writer(fp,lineterminator='\n').writerow([f.relative_to(out),f.stat().st_size,temp['pre']])
        assert f.parent==target and out in f.resolve().parents
        f.unlink()
    retire(post)
assert l.eligibility()
