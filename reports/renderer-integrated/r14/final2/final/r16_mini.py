"""Check the two instanced workloads and separate Metal allocation from process peaks."""
import csv, json, hashlib, statistics
from pathlib import Path
B=Path(__file__).resolve().parent
A=B.parents[1]/'final'
def read(file):
    return json.loads(file.read_text())
def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def collect(folder, key):
    root=folder/'huge'/key
    signed=read(folder/'verified.json')[key]
    timed=read(root/'timed.json')
    meta=read(root/'controls.json')
    trace=read(root/'trace/result.json')
    post=read(root/'post/result.json')
    raw=trace['result']
    assert signed['head']==timed['head']==read(folder/'registry.json')['head']
    assert signed['seeds']==[timed['seed']]==[17431] and signed['cap']==timed['cap']==12
    assert signed['tag']==timed['backend']=='instanced' and timed['clean'] is True
    assert len(timed['ms'])==len(timed['cy_ms'])==3
    assert statistics.median(timed['ms'][1:])==signed['neo_ms']
    assert statistics.median(timed['cy_ms'][1:])==signed['cycles_ms']
    assert raw['metal_rt'] and raw['device']=='Apple M4 Pro' and raw['metal']<32*2**30
    assert trace['peak'][0]<24*2**30 and trace['peak'][1]<27*2**30
    hashes=[r['sha'] for r in post['result']['rows']]
    assert len(hashes)==3
    for i,h in enumerate(hashes):
        f=root/'post'/f'{i}.rgb'
        if f.exists():assert h==sha(f)
    r=read(root/'ref/result.json')['result']['rows']
    assert [(x['seed'],x['spp']) for x in r]==[(233,256),(9941,256)]
    return dict(build=signed['head'],owner=timed['owner'],source=timed['source']['sha256'],
                camera=meta['camera'],native=meta['native_sha'],settings=meta['expected'],
                stages=raw['stages'],continuations=raw['continuations'],neo_hot=timed['ms'][1:],
                cycles_hot=timed['cy_ms'][1:],neo_ms=signed['neo_ms'],cycles_ms=signed['cycles_ms'],
                trace_ms=statistics.median(raw['trace_ms'][1:]),metal_mib=raw['metal']/2**20,
                process_mib=trace['peak'][0]/2**20,compiler_included_mib=trace['peak'][1]/2**20,
                noise=signed['neo_noise'],abs_bias=signed['neo_bias'],worst=signed['neo_worst'],
                output_hashes=hashes,reference_hashes=[x['rgb_sha256'] for x in r])

def main():
    results={}
    for key in ('junk','spring'):
        a,b=(collect(folder,key) for folder in (A,B))
        assert a['build']!=b['build']
        assert all(a[k]==b[k] for k in ('source','camera','settings'))
        diff={k:b[k]-a[k] for k in ('neo_ms','trace_ms','metal_mib','process_mib','compiler_included_mib','noise','abs_bias','worst')}
        results[key]=dict(first=a,second=b,delta=diff,wall_saving_pct=100*(1-b['neo_ms']/a['neo_ms']),
             same_output=len(set(a['output_hashes']+b['output_hashes']))==1,
             same_reference=a['reference_hashes']==b['reference_hashes'],same_export=a['native']==b['native'])
        print(key,'delta',diff,'saving',results[key]['wall_saving_pct'],'same output/reference/export',
              results[key]['same_output'],results[key]['same_reference'],results[key]['same_export'])
    (B/'r16-mini.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
