"""Independent linear measures on a fixed grid. Coordinates are used only for review."""
from pathlib import Path
from tables import D,R,save,digest
from review_aov import blocks,read_aov,read_film,rms
import sys,json,numpy as np
Y=np.array([.2126,.7152,.0722])
ref=np.load(D/'perfume_glass-small.npy',allow_pickle=False).astype(float)
region=np.s_[196:231,309:339]
def summary(x):
    a=blocks(x[region]);b=blocks(ref[region])
    err=x-ref
    strip=err[285:360,355:372]
    return dict(inside_rmse=rms(err[region]),inside_bias_pct=100*err[region].mean()/ref[region].mean(),
        inside_rgb_sd=(x[region]@Y).std(),block_sd=a.std(),block_sd_8192=b.std(),block_sd_pct=100*a.std()/b.std(),
        block_rmse=rms(a-b),block_corr=np.corrcoef(a,b)[0,1],corner_rmse=rms(err[262:285,355:372]),
        right_rmse=rms(err[152:238,355:388]),inner_rmse=rms(err[154:194,359:368]),
        reflection_rmse=rms(err[262:,247:392]),band_rmse=rms(strip),rim_rmse=rms(strip[:,0]),
        rest_rmse=rms(strip[:,1:]),rim_share_pct=100*np.square(strip[:,0]).sum()/np.square(strip).sum(),
        rim_mean_y=(x[285:,355]@Y).mean(),rim_bias_y=(strip[:,0]@Y).mean(),rim_bias_r=strip[:,0,0].mean())
def diagnostic():
    results=[]
    for z in [73,389,607,1709,8867,3209]:
        p=D/'sampled/p'/str(z)
        stats=json.loads((p/'stats.json').read_text())
        assert stats['seed']==z and stats['diagnostic'] and stats['ref']==digest(D/'perfume_glass-small.npy')
        assert json.loads((p/'request.json').read_text())['flags']['NB_STILL_EXACT_GUIDES']==0
        v=np.fromfile(p/'variance.bin',dtype='<f4').reshape(360,640)
        rgb,alb,nor=read_aov(p)
        assert np.isfinite(v).all() and np.min(v)>=0
        for stage,x in [('raw',rgb),('oidn',np.fromfile(p/'filtered.bin',dtype='<f4').reshape(ref.shape).astype(float)),('rgb',read_film(p))]:
            results.append(dict(seed=z,stage=stage,ticket=stats['ticket'],inside_se=np.median(v[region]**.5),
                inside_albedo_sd=alb[region].std((0,1)).max(),inside_normal_sd=nor[region].std((0,1)).max(),**summary(x)))
    save('glass-signal',results)
def main(args):
    diagnostic()
    result=[]
    for batch in args:
        for p in sorted((D/batch/'p').iterdir()):
            if not (p/'stats.json').exists():continue
            r=json.loads((p/'stats.json').read_text())
            assert r['output']==digest(next(p.glob('*.f32'))) and r['ref']==digest(D/'perfume_glass-small.npy')
            arm=p.name[0] if p.name[0].isupper() else 'Cycles'
            q=dict(batch=batch,arm=arm,seed=r['seed'],run=p.name,ticket=r['ticket'],**summary(read_film(p)))
            result.append(q)
        for arm in sorted(set(x['arm']for x in result if x['batch']==batch)):
            rows=[x for x in result if x['batch']==batch and x['arm']==arm]
            assert len(rows)==(1 if arm=='Cycles' else 6)
            print(batch,arm,'average inside|blocks ratio%, rms, corr| edge corner band peakband reflection',*[round(np.mean([x[k]for x in rows]),6)for k in ['inside_rmse','block_sd_pct','block_rmse','block_corr','right_rmse','corner_rmse','band_rmse']],round(max(x['band_rmse'] for x in rows),6),round(np.mean([x['reflection_rmse'] for x in rows]),6))
    if result:save('glass-regions',result)
if __name__=='__main__':main(sys.argv[1:])
