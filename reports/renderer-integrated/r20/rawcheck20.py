"""Reconcile captures from the renderer input, reconstructed surface and displayed output."""
from pathlib import Path
import json,csv,hashlib,statistics,sys
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
dest=[]
for lab in ('perfumeRaw','monsterRaw','classRaw'):
    d=r/'evidence'/lab
    if not (d/'manifest.json').is_file():continue
    m=read(d/'manifest.json')
    if m['rc']:continue
    for i,seed in enumerate([17431,7927],1):
        ref=read(d/f'reference-{i}.json')
        receipts=list(csv.reader((d/'buffers.csv').open()))
        cy=read(d/f'cycles{i}/result.json')['result']
        if lab=='classRaw':
            measures=read(d/f'cycles{i}/native-tiles.json')
            assert measures['actual']==[[p,256,32,seed] for p in ['start','done']]*3
        for arm in (['rawA'] if lab=='perfumeRaw' else ['rawA','rawD']):
            suffix='' if arm=='rawA' else '-density'
            t=read(d/f'quality-{i}{suffix}.json')
            p=read(d/f'raw-{i}{suffix}.json')
            assert p['diagnostic'] and t['diagnostic'] and t['owner']==p['owner']==m['owner']
            assert t['tree']==p['tree']==read(r/f'builds/{arm}.json')['tree']
            assert p['ref']==t['reference']==ref['target'] and p['source']==ref['source']
            assert p['seed']==t['seed']==seed and t['cy_raw']==cy['rows'][0]['rgb_sha256']
            top=f'post{i}{suffix}'
            for z in ('prior','sent'):
                hit,=[v for v in receipts if v[0]==f'{top}/{z}.f32']
                assert hit[2]==p[z]['digest']
            for k in ['full',*p['prior']['rois']]:
                a,b=[p[z]['score'] if k=='full' else p[z]['rois'][k] for z in ('prior','sent')]
                row=dict(scene=p['scene'],seed=seed,owner=p['owner'],arm=arm,tree=p['tree'],area=k,raw_bias=a['bias_pct'],sent_bias=b['bias_pct'],filter_delta=b['bias_pct']-a['bias_pct'],raw_noise=a['noise_pct'],sent_noise=b['noise_pct'])
                dest.append(row)
                if k=='full':
                    row.update(final_noise=t['neo']['noise_pct'],final_bias=t['neo']['bias_pct'],channel=t['neo']['worst_pct'],cy_noise=t['cycles']['noise_pct'],cy_bias=t['cycles']['bias_pct'])
                    print(lab,seed,arm,*[round(row[z],3) for z in ('raw_bias','sent_bias','final_bias','final_noise','cy_noise','channel')])
if dest:
    with (r/'raw-diagnosis.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(dest[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(dest)
