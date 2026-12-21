from signals import *
from pathlib import Path
ref,n,se,mu,raw,out,alb,nor,d=loadin('w','light')
data=[np.fromfile(folder/'light.bin',dtype='<u4').reshape(360,640,12)/8192. for folder in sorted((D/'light/w').glob('*-meterl'))]
a=np.stack(data)/n[...,None]
ref0,n0,se0,mu0,raw0,out0,*_=loadin('w')
print('max delta n, raw, out', *(abs(x-y).max() for x,y in ((n,n0),(raw,raw0),(out,out0))), 'shape',a.shape)
assert np.array_equal(n,n0) and np.allclose(raw,raw0,atol=.00001)
a=a.transpose((3,0,1,2))
assert abs(a[:3].sum(0)-a[3:5].sum(0)).max()<.001
nee=a[9]
hit=a[:3].sum(0)
rest=mu-hit-nee
print('other p0/50/90/100',np.percentile(rest,[0,50,90,100]))
mse=((out-ref)**2).mean(-1)
results=[]
for region,box in [('all',np.s_[:,:]),('upper',np.s_[60:180,160:320]),('lower',np.s_[180:280,160:360]),('shadow',np.s_[240:,360:]),('high_se',se.max(0)>.1),('p99_se',se.mean(0)>np.percentile(se.mean(0),99))]:
    mask=np.zeros((360,640),dtype=bool)
    mask[box]=True
    select=lambda v:v[:,mask]
    mean=lambda v:select(v).mean()
    var=lambda v:select(v).var(0,ddof=1).mean()
    cov=lambda v:np.mean((select(v)-select(v).mean(0))*(select(mu)-select(mu).mean(0)))*1.5
    r=dict(region=region,pixels=mask.sum(),err_pct=100*select(mse).sum()/mse.sum(),mean_spp=mean(n),luma=mean(mu),mis=mean(a[6])/mean(a[5]),mis999_pct=100*mean(a[8])/mean(hit),hit_light0_pct=100*mean(a[3])/mean(hit),hit_count=mean(a[5]),nee_count=mean(a[11]),sq_hit=mean(a[7]),sq_nee=mean(a[10]),var=var(mu))
    for i,x in zip(('first','glass','diffuse','light0','light1','nee','other'),(*a[:5],nee,rest)):
        r[i+'_pct']=100*mean(x)/mean(mu)
        r[i+'_cov_pct']=100*cov(x)/var(mu)
    results.append({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})
    print(region,mask.sum(),*[round(r[k],2) for k in ('err_pct','mis','mis999_pct','hit_light0_pct','first_cov_pct','glass_cov_pct','diffuse_cov_pct','nee_cov_pct','other_cov_pct')])
with (Path(__file__).parent/'light.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=results[0].keys(),lineterminator='\n')
    writer.writeheader();writer.writerows(results)
