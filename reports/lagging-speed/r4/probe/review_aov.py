"""Linear diagnostics. Fixed error is estimated by removing independent per-seed variance from total MSE."""
import sys,csv,json,hashlib,itertools
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
regions=dict(inside=(309,196,339,231),inner=(359,154,368,194),right=(355,152,388,238),reflection=(247,262,393,360))
def read_aov(folder):
    with (folder/'layers.aov').open('rb') as f:
        w,h=np.fromfile(f,dtype='<u4',count=2)
        assert (w,h)==(640,360)
        data=np.fromfile(f,dtype='<f4').reshape(3,h,w,3).astype(np.float64)
    assert np.isfinite(data).all()
    return data
def read_film(folder):
    return np.fromfile(next(folder.glob('*.f32')),dtype='<f4').reshape(360,640,3).astype(np.float64)
def rms(x):return np.sqrt(np.mean(x*x))
def detail(images,ref):
    residual=images-ref
    mse=np.mean(residual**2)
    variance=np.var(images,axis=0,ddof=1).mean()
    return dict(rmse=mse**.5,seed_sd=variance**.5,systematic=max(mse-variance,0)**.5,random_share=100*variance/max(1.e-24,mse))
def grad(x):
    return np.hstack([np.diff(x,n=2,axis=a).reshape(len(x),-1) for a in [1,2]])
def blocks(x):return np.array([col.mean() for row in np.array_split(x,7) for col in np.array_split(row,6,axis=1)])
def ridge(x):
    y=x.mean(axis=-1)
    return np.r_[y[152:189,378:382].max(-1),y[190:237,380:384].max(-1)]
def stats(x,ref):
    ratio=ridge(x)/ridge(ref)
    out={'ridge_ratio':float(np.median(ratio)),'ridge_lows':int((ratio<.5).sum())}
    for col in (360,365):
        # Two two-pixel lines. Keep raw peak and gap contrast separate.
        def profile(rgb):
            y=rgb[154:194].mean(-1)
            peak=y[:,col:col+2].max(-1)
            bg=.5*(y[:,col-1]+y[:,col+2])
            return peak,peak-bg
        peak,span=profile(x)
        rp,rs=profile(ref)
        name=f'line{col}_'
        out.update({name+'peak':float(peak.mean()/rp.mean()),name+'contrast':float(span.mean()/rs.mean()),
            name+'mae':float(abs(span-rs).mean()),name+'lows':int((peak<.5*rp).sum())})
    for title,(a,b,c,d) in regions.items():
        p=x[b:d,a:c];r=ref[b:d,a:c]
        out.update({title+'_rmse':float(rms(p-r)),title+'_bias':float(100*(p.mean()/r.mean()-1))})
        if title=='inside':
            y,z=blocks(p),blocks(r)
            out.update(contrast=float(y.std()/z.std()),level_rmse=float(rms(y-z)),structure=float(np.corrcoef(y,z)[0,1]))
        if title=='reflection':
            high=grad((p-r)[None,...])
            out.update(hf_p99=float(np.percentile(abs(high),99)))
    return out
def main(batch):
    gt=np.load(D/'perfume_glass-small.npy').astype(float)
    x={};raw={};albedo={};normal={}
    for mode in ('full','integrated'):
        files=[D/batch/'p'/f'{mode}-{s}' for s in [73,389,607]]
        aovs=np.array([read_aov(f) for f in files])
        x[mode]=np.array([read_film(f) for f in files])
        raw[mode],albedo[mode],normal[mode]=aovs.transpose(1,0,2,3,4)
    rows=[]
    for title,(a,b,c,d) in regions.items():
        sl=np.s_[:,b:d,a:c]
        r=gt[b:d,a:c]
        print(title,'reference',r.mean(),'raw mismatch',rms((raw['full']-raw['integrated'])[sl]),'filter sensitivity',rms((x['full']-x['integrated'])[sl]))
        for arm,y in [('raw',raw['full']),('ideal',x['full']),('integrated',x['integrated'])]:
            z=y[sl]
            features=detail(z,r)
            high=detail(grad(z),grad(r[None,...]))
            rows.append(dict(region=title,arm=arm,refmean=r.mean(),bias_pct=100*(z.mean()/r.mean()-1),**features,**{'hf_'+k:v for k,v in high.items()},guide_diff=rms((x['full']-x['integrated'])[sl]),path_diff=rms((raw['full']-raw['integrated'])[sl]),albedo_diff=rms((albedo['full']-albedo['integrated'])[sl]),normal_diff=rms((normal['full']-normal['integrated'])[sl])))
            print(arm,'bias% rmse randomSD systematic random% hfRandom%',*[round(v,6) for v in (rows[-1]['bias_pct'],*features.values(),high['random_share'])])
    with (D/batch/'aov.csv').open('w') as f:
        out=csv.DictWriter(f,rows[0].keys(),lineterminator='\n');out.writeheader();out.writerows(rows)
    for arm,y in [('gt',gt),('raw',raw['full'].mean(0)),('ideal',x['full'].mean(0)),('integrated',x['integrated'].mean(0))]:
        print(arm,' '.join(k+'='+str(round(v,5)) for k,v in stats(y,gt).items() if k in ('contrast','ridge_lows','ridge_ratio','structure','hf_p99','level_rmse')))
if __name__=='__main__':main(sys.argv[1])
