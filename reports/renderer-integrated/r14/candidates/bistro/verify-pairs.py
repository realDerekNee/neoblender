"""Independent, diagnostic only. Require actual local alternating runs and a completed FIFO lease."""
from pathlib import Path
import sys,datetime,json,hashlib,statistics,numpy as np,re
sys.path.insert(0,str(Path.cwd()/'.integrate/rc14'))
import lane13 as l
from metrics13 import score
from risk14 import project_guard
base=l.o/'candidates/bistro'
key=sys.argv[1]
assert key in ('monster','classroom')
root=base/('ab-'+key)
lease=l.read(root/'lease.json')
assert lease['diagnostic_only'] and lease['exclusive']
queue=(root/'ticket.log').read_text().splitlines()
def stamp(s):return datetime.datetime.strptime(s.split(' PST ')[0]+' 2026','%a %b %d %H:%M:%S %Y')
assert len(queue)==4 and queue[3].endswith('RETURN 0')
assert queue[1].endswith('TAKE '+lease['owner']) and queue[2].endswith('END '+lease['owner'])
seconds=(stamp(queue[2])-stamp(queue[1])).total_seconds()
assert 0<seconds<300
ref=l.o/'production'/key
assert l.digest(ref/'common.npy')==lease['reference']==l.read(ref/'receipt.json')['linear']
image=np.load(ref/'common.npy').astype(float)
def frames(path):
    x=np.fromfile(path,dtype='<f4').reshape(image.shape).astype(float)
    assert np.isfinite(x).all()
    return x
def check(d):
    msg=(d/'run.log').read_text()
    req=l.read(d/'request.json')
    owner=lease['owner']
    assert req['owner']==owner and req['exclusive_preflight'] and req['head']==lease['head']
    assert ' lock '+owner+' ' in msg and ' end '+owner+' 0' in msg
    assert not re.search('(?mi)^DISCARD|GPU Hang|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry',msg)
    assert req['program']==l.digest(req['command'][0])
    return req
cy=check(root/'cycles')
assert cy['program']==l.digest(l.blender)
control=l.read(root/'control.json')
assert control['metrics']==score(frames(root/'cycles/32-17431.rgb'),image)
q=l.read(root/'pair-4.json' if (root/'pair-4.json').exists() else root/'pair-2.json')
assert q['control']==control
data={}
for i,item in enumerate(q['measurements'],1):
    side='ABBA'[i-1]
    folder=root/(side+str(i))
    assert l.read(folder/'record.json')==item and item['side']==side
    spec=check(folder/'trace')
    program=l.binary.parent/'production' if side=='A' else l.root/'.integrate/bistro14/bin/production'
    assert spec['program']==item['program']==l.digest(program)
    project_guard(program.parent,spec['command'],dict(spec['flags'],NB_BENCH_STOP_ON_RESET=1))
    assert check(folder/'capture')['program']==l.digest(l.blender)
    path=folder/'post/2.rgb'
    assert item['pixels']==l.digest(path)
    rgb=frames(path)
    assert item['metrics']==score(rgb,image)
    assert item['warm']==statistics.median(item['times'][1:])
    data[folder.name]=rgb
def compare(a,b):
    baseline=l.read(root/a/'controls.json')['files'];candidate=l.read(root/b/'controls.json')['files']
    d=data[b]-data[a]
    return dict(changed_files=sorted(k for k in baseline.keys()|candidate.keys() if baseline.get(k)!=candidate.get(k)),
              changed_pixels=int((d!=0).any(2).sum()),absolute_peak=float(abs(d).max()),
              delta_noise_pct_points=score(data[b],image)['noise_pct']-score(data[a],image)['noise_pct'],
              band_mean_delta=[float(x.mean()) for x in np.array_split(d,9,axis=0)])
res=dict(external=False,certification=False,key=key,hold_s=seconds,
      delta_pct=q['delta_pct'],time_ms=q['medians'],comparisons={'A1-B2':compare('A1','B2')})
if len(data)==4:
    res['comparisons'].update({'A1-A4':compare('A1','A4'),'A4-B3':compare('A4','B3'),'B2-B3':compare('B2','B3')})
for k,d in res['comparisons'].items():print(k,len(d['changed_files']),d['changed_pixels'],d['delta_noise_pct_points'])
l.write(res,root/'verified-ab.json')
