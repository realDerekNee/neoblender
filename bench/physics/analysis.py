"""Reduce evidence, retaining signed errors and per-frame diagnostics."""
from score import *
from ledger import save as write

def movie(n,k):
    return np.fromfile(work/'motion'/n/(k+'.rgba'),'u1').reshape(17,128,192,4)[...,:3].astype(float)
def rms(x):return np.sqrt(np.mean(x*x))
def summarize():
    out=[]
    for n in ['video-denoise','video-10x','radius0']:
        ref=movie(n,'reference')
        for tag in ['still','candidate']:
            a=movie(n,tag)
            e=a-ref
            y=20*np.log10(255/np.sqrt(np.mean(e**2,axis=(1,2,3))))
            for i in range(len(ref)):
                # Same centre half ROI in all frames. Motion mask depends only on the two reference frames.
                dynamic=np.max(abs(ref[i]-ref[i-1]),-1)>16 if i else None
                out.append(dict(branch=n,mode=tag,frame=i,psnr=y[i],mean_delta=e[i].mean(),
                          centre_mae=np.mean(abs(e[i,32:96,48:144])),t_rmse=rms(e[i]-e[i-1]) if i else '',
                          moving_mae=np.mean(abs(e[i][dynamic])) if i else '',moving_pixels=dynamic.sum() if i else 0))
            print(n,tag, 'PSNR mean/worst/frame', y.mean(),y.min(),y.argmin(), 'temporal',rms(np.diff(e,axis=0)),
                 'centre',np.mean(abs(e[:,32:96,48:144])),'moving',np.mean([r['moving_mae'] for r in out[-16:]]),
                 'mean',e.mean())
            if tag=='still': base_psnr=y
            else: print('passed frames',sum(y>=base_psnr))
    write('motion.csv',out)
    rows=[r for r in csv.DictReader(open(work/'checks.csv'))]
    primary=[]
    for n,sha in refs.items():
        path=next(k for k in ('heads','latest','metal') if (work/k/n/'inputs.json').exists())
        assert (work/path/n/'revision.txt').read_text().strip()==sha
        cut=[r for r in rows if r['branch']==n and r['run']==path]
        assert len(cut)==45
        primary+=cut
    write('primary.csv',primary)
    table=[]
    for k in dict.fromkeys(r['check'] for r in primary):
        test=[r for r in primary if r['check']==k]
        assert len(test)==len(refs)
        table.append(dict(check=k,unit=test[0]['unit'],limit=test[0]['limit'],**{t['branch']:t['value'] for t in test},
                         pass_count=sum(t['passed']=='True' for t in test)))
    write('matrix.csv',table)
    print('split nrmse',nrmse(load(work/'cornell-233.f32',64,64),load(work/'cornell-9941.f32',64,64)))
    for label,branch in [('metal','renderer-core'),('cpu','core')]:
        changed=[]
        for f in (work/label/branch).glob('*.f32'):
            d=np.abs(np.fromfile(f,'<f4')-np.fromfile(work/label/'fixed-core'/f.name,'<f4'))
            if d.max(): changed.append((f.stem,float(d.max())))
        print(label, 'changed',changed)
    for f in sorted((work/'needleSharp/renderer-caustics').glob('*.f32')):
        a=load(f,32,64)
        print(f.stem, 'mean / median / max',a.mean(),np.median(a),a.max())
    for prefix in ['fixed','r48raw','r48','spatial','off']:
        for s in ('di','cornell'):
            data=[abs(float(r['value'])) for r in rows if r['run']==prefix and r['check'].startswith(s) and '_channel' in r['check']]
            if data:print(prefix,s,max(data))
    print('total images',sum(len(json.loads(p.read_text())['cases']) for p in work.glob('*/*/inputs.json')))
if __name__=='__main__':summarize()
