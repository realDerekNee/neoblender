"""Independent reconstruction from archived 32-bit EXRs. Diagnostic, no cross-version ranking."""
from lane13 import *
import OpenEXR,csv
def reconstruct(scheme,scene):
    src=report/'round1'/scheme
    r=read(src/'results.json')[scene]['ref']
    assert r['spp']==8192 and r['chunks']==8 and r['blender']=='5.3.0' and r['device']=='METAL' and not r['adaptive'] and r['denoiser']=='NONE'
    files=[src/'ref_chunks'/scene/f'chunk_{idx:06}_1024.exr' for idx in range(0,8192,1024)]
    out=o/'archive'/scene; out.mkdir(exist_ok=True,parents=True)
    sub=np.zeros((2,720,1280,3),dtype=np.float64)
    for i,p in enumerate(files):
        rgb=OpenEXR.File(str(p)).channels()['RGBA'].pixels[...,:3]
        assert rgb.dtype==np.float32 and np.isfinite(rgb).all()
        sub[i%2]+=rgb/4
    ref=sub.mean(axis=0)
    np.save(out/'common.npy',ref)
    write(dict(blend=digest(src/'blend'/f'{scene}.blend'),archive=r,halves=score(*sub),files={p.name:digest(p) for p in files},
               linear=digest(out/'common.npy'),status='historical diagnostics only'),out/'check.json')
    return ref
def main():
    eq=reconstruct('eq6','phone_dark')
    results=[]
    for nr,mode in [(125,'ref80e085'),(145,'refSlot85')]:
        x=report/'core'/f'round{nr}'
        actual=read(x/'cycles/actual.json')
        for t in csv.DictReader((x/'seed.csv').open()):
            if t['mode']!=mode or t['scene']!='phone_dark':continue
            sid=t['seed']
            controls=actual['phone_dark_'+sid]['settings']
            assert controls['sample_clamp_indirect']==controls['blur_glossy']==0 and controls['glossy_bounces']==12
            a=x/'phone_dark'/(mode+'_'+sid)/'linear.f32'
            b=x/'cycles'/('phone_dark_'+sid+'.f32')
            neo,cy=load(a,eq.shape),load(b,eq.shape)
            n,c=score(neo,eq),score(cy,eq)
            row=dict(round=nr,mode=mode,seed=sid,cap=t['spp'],effective=t['avg_spp'],trace_ms=t['trace_ms'],
                     per_effective_ms=float(t['trace_ms'])/float(t['avg_spp']),warm_ms=t['ms'],pairwise_pct=score(neo,cy)['nrmse_pct'],
                     neo_noise=n['noise_pct'],cy_noise=c['noise_pct'],neo_nrmse=n['nrmse_pct'],cy_nrmse=c['nrmse_pct'],
                     neo_energy=n['bias_pct'],cy_energy=c['bias_pct'],neo_worst=n['worst_pct'],cy_worst=c['worst_pct'],
                     passes_noise=n['noise_pct']<=c['noise_pct'],both=passes(n,c),neo_sha=digest(a),cy_sha=digest(b))
            results.append(row)
            print(nr,sid,*[round(float(row[k]),4) for k in ['effective','per_effective_ms','pairwise_pct','neo_noise','cy_noise','neo_energy','cy_energy']],row['both'])
    assert len(results)==6
    with (o/'core-recheck.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    reconstruct('eq5','speaker_light')
if __name__=='__main__':main()
