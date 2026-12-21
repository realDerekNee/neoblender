"""Describe observed spatial errors and the analytic ceiling on raw mixing, without changing a renderer."""
from panels21 import r,load,table,gradient,Image,np,csv,math,sys
from pathlib import Path
import subprocess as sp,statistics
proposal=load(r/'builds/candidate.json')['tree']
base=proposal+':crates/neoblender-render/src/huge/instanced'
method=sp.check_output(['git','show',base+'/adaptive.rs'],text=True)
assert 'n as f32 / (n as f32 + 32.)' in method and 'let trust = (confidence * confidence).min(0.5);' in method
assert 'let weight = trust * signal / (signal + residual + 1.0e-20);' in method
assert 'adaptive::retain_detail(w as usize, budgets, &color, &mut rgb);' in sp.check_output(['git','show',base+'.rs'],text=True)
stats=[];out=[]
for label in ['barcaC','fixedBarca']:
    folder=r/'evidence'/label
    if label=='barcaC':
        for i in [1,2]:
            a=load(folder/f'post{i}/result.json')['result']['layer_traces']['RenderLayer']['adaptive']
            for frame,t in enumerate(a['frames']):
                h=t['histogram']
                assert sum(h)==1920*1080
                e=sum(j*count for j,count in enumerate(h))/sum(h)
                assert abs(e-t['mean'])<1e-9
                bound=sum(min(.5,(j/(j+32))**2)*count for j,count in enumerate(h))/sum(h)
                stats.append(dict(seed=[17431,7927][i-1],frame=frame,mean=e,pct_at_4=100*h[4]/sum(h),
                            pct_le8=100*sum(h[:9])/sum(h),max_avg_raw_weight_pct=bound*100))
    im=Image.open(r/f'detail-{label}.png').convert('RGB')
    for row in csv.DictReader((r/f'detail-{label}.csv').open()):
        y,width,height=map(int,(row['top'],row['w'],row['h']))
        def vec(x):
            a=np.asarray(im.crop((x,y,x+width,y+height)),dtype=np.int64)
            return np.concatenate([np.diff(a,axis=j).flatten() for j in (0,1)])
        ref=vec(18)
        for x,role in [(320,'cycles'),(622,'neo')]:
            v=vec(x)
            norm=math.sqrt((v@v)/(ref@ref))
            cosine=(ref@v)/math.sqrt(float(v@v)*float(ref@ref))
            projection=float(row['grad_'+role[0]])
            assert abs(norm*cosine-projection)<1e-10
            out.append(dict(label=label,seed=row['seed'],name=row['name'],engine=role,relative_norm=norm,
                cosine=cosine,projection=projection))
table(r/'strength.csv',out)
table(r/'weight-limit.csv',stats)
print(stats[-1])
for label in ('barcaC','fixedBarca'):
    for engine in ('neo','cycles'):
        a=[q for q in out if q['label']==label and q['engine']==engine]
        print(label,engine,*(round(statistics.median(z[k] for z in a),4) for k in ('relative_norm','cosine','projection')))
