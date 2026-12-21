"""Export measured sample counts and per-seed decisions, without granting eligibility."""
from pathlib import Path
import csv,json,statistics
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def table(name):
    with (D/name).open() as fp:return list(csv.DictReader(fp))
tickets={r['scene']:r for r in table('tickets.csv')}
v=read(D/'verified.json')
out=[]
for key in ('phone_dark','perfume_glass','speaker_light'):
    if key not in tickets or tickets[key]['clean_ticket']!='True':continue
    label='perfume-complete' if key=='perfume_glass' else key+'-trials'
    data=table(label+'.csv')
    ref,=[r for r in data if r['tag']=='cycles']
    for r in data:
        cy=r['tag']=='cycles'
        tag='cycles' if cy else '-'.join(r[k] for k in ['tag','cap','seed'])
        record=read(D/'stills'/key/tag/'record.json')
        t=record['row']
        assert record['head']==r['head']==tickets[key]['head'] and record['owner']==r['owner']==tickets[key]['pid']
        assert record['reference']==r['ref']==ref['ref'] and record['raw']==r['raw']
        frames=t['measured_ms'] if cy else t['steps']['ms']
        assert len(frames)>=2 and abs(statistics.median(frames)-float(r['ms']))<.002
        if not cy:
            trace=t['active']
            n=t['w']*t['h']
            counts=trace[0][0]*n
            assert all(p==n and 0<=active<=n for step,active,p in trace)
            for (step,active,p),nxt in zip(trace,trace[1:]+[[int(r['cap'])]]):
                assert 0<=nxt[0]-step<=int(r['cap'])
                counts+=(nxt[0]-step)*active
            assert abs(counts/n-float(r['avg_spp']))<1e-9
        a=v.get(key,{})
        selected=not cy and a.get('tag')==r['tag'] and str(a['cap'])==r['cap']
        eye=read(D/'review/decisions.json').get(tag,{}) if not cy and key=='perfume_glass' else {}
        out.append(dict(scene=key,tier=tag,seed=r['seed'],cap=r['cap'],avg_spp=r['avg_spp'],first_ms=t['first_ms'],hot_ms=json.dumps(frames),median_ms=r['ms'],trace_ms=r['trace'],denoise_ms=r['denoise'],denoiser=t['denoiser'],noise_pct=r['noise_pct'],cy_noise_pct=ref['noise_pct'],bias_pct=r['bias_pct'],worst_pct=r['worst_pct'],noise_ok=r['noise_ok'],energy_ok=r['energy_ok'],dark=eye.get('dark'),right=eye.get('right'),reflection=eye.get('reflection'),selected=selected,owner=r['owner'],head=r['head'],ref_sha=r['ref'],linear_sha=r['raw']))
if out:
    with (D/'products.csv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=out[0],lineterminator='\n')
        w.writeheader();w.writerows(out)
    print('Verified',len(out),'timed product rows')
