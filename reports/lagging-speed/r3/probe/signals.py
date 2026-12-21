from review_aov import *
from metrics import score
luma=np.array([.2126,.7152,.0722])
def read(data):
    a,c,n=[np.fromfile(data/(i+'.bin'),dtype='<f4').reshape(360,640,4).astype(float) for i in 'acn']
    count=a[...,3]
    raw,alb,nor=read_aov(data)
    assert abs(raw-c[...,:3]/count[...,None]).max()<.0001
    mu=raw@luma
    variance=np.maximum(0,(c[...,3]/count-mu**2)/(count-1))
    return count,variance**.5,mu,raw,read_film(data),alb,nor,n[...,3]/count
def loadin(k,batch='signals'):
    ref=np.load(D/('water.npy' if k=='w' else 'perfume_glass-small.npy')).astype(float)
    inputs=[read(data) for data in sorted((D/batch/k).glob('*-meter*'))]
    return ref,*[np.stack(q) for q in zip(*inputs)]
def analyze(k):
    ref,n,se,mu,raw,out,alb,nor,d=loadin(k)
    masks={'film':np.ones_like(n,dtype=bool)}
    mse=((out-ref)**2).mean(-1)
    if k=='p':
        for name,(x,y,u,v) in dict(regions,corner=(355,262,372,285),band=(355,285,372,360)).items():
            mask=np.zeros_like(n,dtype=bool);mask[:,y:v,x:u]=1
            masks[name]=mask
    else:
        for name,mask in [('top-glass',np.s_[:,60:180,160:320]),('bottom-glass',np.s_[:,180:280,160:360]),('shadow',np.s_[:,240:,360:])]:
            a=np.zeros_like(n,dtype=bool);a[mask]=1;masks[name]=a
        for thr in [.005,.01,.02,.03,.05,.1,.2]:
            masks['se>'+str(thr)]=se>thr
        masks['peak']=np.max(ref,axis=-1)[None,...]+0*n>1
    for tag,mask in masks.items():
        rmse=lambda v:np.sqrt(np.mean((v-ref)[mask]**2))
        print(tag,'px%',round(100*mask.mean(),2),'share',round(100*mse[mask].sum()/mse.sum(),2),'spp avg=%.2f max%%=%.1f'%(n[mask].mean(),100*(n[mask]==n.max()).mean()),'se p50/90',np.round(np.percentile(se[mask],[50,90]),4),'mean raw',round(mu[mask].mean(),4),'rmse %.5f → %.5f'%(rmse(raw),rmse(out)))
if __name__=='__main__':
    for k in sys.argv[1:]:analyze(k)
