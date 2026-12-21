"""Secondary measures computed from the same full-resolution timed speaker films."""
import sys,csv,json
from tables import D,R,save,digest
import numpy as np
reference=D/'speaker_light.npy'
sha=digest(reference)
ref=np.load(reference,allow_pickle=False).astype(float).reshape(720,1280,3)
results=[]
memo={}
def measure(path,tag):
    assert digest(path)==tag
    if tag in memo:return memo[tag]
    rgb=np.fromfile(path,dtype='<f4').reshape(ref.shape).astype(float)
    assert np.isfinite(rgb).all()
    error=(rgb-ref)
    sq=np.mean(error*error,axis=-1)
    # The R1 narrow emitter strip. Coordinates stay outside renderer code.
    top=sq[65:110,468:824]
    bins=sq.reshape(45,16,80,16).mean(axis=(1,3))
    y,x=np.unravel_index(np.argmax(bins),bins.shape)
    rem=(sq.sum()-top.sum())/(sq.size-top.size)
    memo[tag]=dict(rmse=float(sq.mean()**.5),strip_rmse=float(top.mean()**.5),outside_rmse=float(rem**.5),
        strip_error_share_pct=float(100*top.sum()/sq.sum()),tile_median=float(np.median(bins)**.5),
        tile_p95=float(np.percentile(bins,95)**.5),tile_p99=float(np.percentile(bins,99)**.5),
        tile_max=float(np.max(bins)**.5),tile_x=int(x*16),tile_y=int(y*16))
    return memo[tag]
for r in csv.DictReader((R/'frames.csv').open()):
    if r['code']!='s':continue
    assert r['reference_sha']==sha
    path=D/r['batch']/'s'/r['run']
    film,=[q for q in path.iterdir() if q.suffix in ('.f32','.rgb')]
    diag=measure(film,r['linear_sha'])
    if r.get('strip_mse'):
        assert abs(diag['strip_rmse']**2-float(r['strip_mse']))<1e-10
        assert abs(diag['outside_rmse']**2-float(r['outside_mse']))<1e-10
    results.append(dict(batch=r['batch'],ticket=r['ticket'],arm=r['arm'],seed=r['seed'],run=r['run'],linear_sha=r['linear_sha'],**diag))
save('speaker-regions',results)
for batch in sys.argv[1:]:
    for group in sorted(set(r['arm']for r in results if r['batch']==batch)):
        subset=[r for r in results if r['arm']==group and r['batch']==batch]
        print(batch,group,*[f"{key}={np.median([r[key]for r in subset]):.6f}" for key in ['strip_rmse','outside_rmse','tile_p95','tile_max']])
