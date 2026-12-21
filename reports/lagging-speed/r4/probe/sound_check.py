"""Inspect each speaker experiment at its measured sample distribution and original exposure."""
from pathlib import Path
import csv,json,sys
from statistics import median
root=Path(sys.argv[1])
def rows(name):
    with (root/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
pairs=rows('pairs')
samples=rows('frames')
def compare(batch,left,right):
    film=[r for r in samples if r['batch']==batch and r['code']=='s']
    ticket,={r['ticket']for r in film}
    c,=[r for r in film if r['arm']=='Cycles']
    x,y=[[r for r in film if r['arm']==a]for a in (left,right)]
    p,=[p for p in pairs if p['ticket']==ticket and p['arms']==left+right]
    assert len(x)==len(y)==int(p['count'])==6
    for a,b in zip(x,y):
        assert a['seed']==b['seed'] and a['reference_sha']==b['reference_sha']==c['reference_sha']
        for f in a,b:
            assert f['cap']=='80'
            flags=json.loads(f['flags'])
            assert flags['NB_STILL_EXACT_GUIDES']==0 and flags['NB_ADAPTIVE']==.03
            assert not flags.get('NB_STILL_PRECISION') and not flags.get('NB_STILL_EMITTER_COVERAGE')
            assert float(f['noise_pct'])<=float(c['noise_pct']) and f['passes']=='True'
    def times(field):
        neo=median(float(r[field]) for r in y)
        control=float(c[field])
        return f'{neo:.2f} / {control:.2f}',sum(float(r[field])<=control for r in y)
    tw,sw=times('wall_ms')
    tl,sl=times('last_wall_ms')
    win=sum(a['active']==b['active']for a,b in zip(x,y))
    return [batch+' '+left+' → '+right,tw,tl,f'{sw} / {sl}',
            *(f"{float(p[s+'_pct']):+.2f}%"for s in ('warm_ms_median','warm_ms_forward','warm_ms_reverse','trace_ms_median','denoise_ms_median')),
            win,p['same']]
print('| 票与对照 | 热帧 Neo / Cycles | 落图帧 Neo / Cycles | 热帧赢 / 落图赢 | 配对 | 正序 | 反序 | 追踪 | 降噪 | 活跃数相同 | 逐位相同 |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for req in sys.argv[2:]:
    key,letters=req.split('/')
    print('| '+' | '.join(map(str,compare(key,*letters)))+' |')
