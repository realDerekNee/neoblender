"""Offline per-ticket reverse-order comparisons. The order experiment cannot replace the primary ticket."""
from pathlib import Path
import csv,json,re,statistics as st,hashlib,sys,math
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
def save(name,rows):
    if not rows:return
    with (r/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
obs=list(csv.DictReader((r/'products-cost.csv').open()))
results=[];diff=[]
for typ in ('phone','speaker'):
    for stg in ('Pair','Reverse','Scenes','Studio'):
        label=typ+stg
        curr=[x for x in obs if x['label']==label]
        if not curr:continue
        folder=r/'evidence'/label
        seq=['aux','prior','oldExact','sp5eb536','spab9971','sp16a645','sp959076','candidate','sparse'] if stg=='Pair' else ['aux','sparse','candidate']
        if stg in ('Scenes','Studio'):seq=read(r/'product-order.json')[stg]
        assert list(dict.fromkeys(x['tag'] for x in curr))==seq
        assert read(r/'builds/aux.json')['tree'].startswith('22bb78e2')
        cg=read(folder/'cycles/record.json')
        assert len(set(x['owner'] for x in curr))==1
        cap=144 if typ=='phone' else 80
        def subset(tag):
            batch=[x for x in curr if x['tag']==tag]
            assert [int(x['seed']) for x in batch]==[365,2027,7919]
            return batch
        def center(arr,k):return st.median(float(x[k]) for x in arr)
        for tag in seq:
            batch=subset(tag); compact=[]; groups=[]
            for row in batch:
                d=folder/f"{tag}-{cap}-{row['seed']}"
                t=read(d/'record.json')
                trace=(d/'run.log').read_text()
                arr=[int(a) for a in re.findall(r'gpu kernel\s+[\d.]+ ms \((\d+) command buffers,',trace)]
                assert len(arr)>1 and min(arr)>0
                groups.extend(arr[1:]);compact.append('compact opaque still' in trace)
                assert t['row']['device']=='metal' and t['row']['denoiser']=='oidn-quality-metal'
                assert t['input']==hashlib.sha256((r.parent.parent/'round1/scenes'/(t['scene']+'.nb')).read_bytes()).hexdigest()
                ctl=read(r.parent/'r15/saved-controls.json')[t['scene']]
                assert t['reference']==cg['reference'] and cg['input']==ctl['sha256']==hashlib.sha256(Path(ctl['path']).read_bytes()).hexdigest()
                assert [float(x) for x in t['flags']['NB_SCENE_TRANSPORT'].split(',')]==[float(x) for x in trace.split('NB_SCENE_EFFECTIVE ',1)[1].splitlines()[0].split(',')]
                assert t['linear']['noise_pct']==float(row['noise'])
                assert t['flags']['NB_ADAPTIVE_MIN']==1 and t['flags']['NB_WAVEFRONT']==1
            assert len(set(compact))==1
            results.append(dict(scene=typ,label=label,owner=curr[0]['owner'],stage=tag,total=center(batch,'total_ms'),trace=center(batch,'trace_ms'),denoise=center(batch,'denoise_ms'),cycles=center(batch,'cy_ms'),actual=center(batch,'actual'),compact=compact[0],commands=st.median(groups),passing=sum(x['pass_linear']=='True' for x in batch)))
        if stg in ('Scenes','Studio'):continue
        left=subset('candidate');right=subset('sparse')
        for a,b in zip(left,right):
            d=dict(label=label,owner=a['owner'],seed=a['seed'],identical=a['raw']==b['raw'])
            for k in ('actual','total_ms','trace_ms','denoise_ms','noise','bias','worst'):
                d['delta_'+k]=float(b[k])-float(a[k])
            diff.append(d)
        print(label,*(round(center(subset(t),'total_ms'),3) for t in ('aux','candidate','sparse')),sum(a['raw']==b['raw'] for a,b in zip(left,right)))
save('product-stages.csv',results)
save('sparse-effect.csv',diff)
