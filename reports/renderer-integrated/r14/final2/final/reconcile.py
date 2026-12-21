"""Reconcile final tables against the clean FIFO tickets and per-seed trials. No renderer calls."""
from pathlib import Path
import csv, math, json, hashlib, statistics as stat
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/name).read_text())
def rows(name):
    with (D/name).open() as fp:return list(csv.DictReader(fp))
def digest(path):
    with Path(path).open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def eq(a,b):return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)
def dump(name,items):
    with (D/name).open('w') as out:
        writer=csv.DictWriter(out,fieldnames=items[0],lineterminator='\n')
        writer.writeheader();writer.writerows(items)
def main():
    reg=read('registry.json');sha=reg['head']
    assert sha==(D.parent/'freeze.txt').read_text().strip()==(D.parent/'revision.txt').read_text().strip()
    tickets={r['scene']:r for r in rows('tickets.csv')}
    grid=rows('summary.csv')
    assert [r['scene'] for r in grid]==reg['suite']+reg['untuned'] and len(grid)==14
    assert [r['untuned']=='True' for r in grid]==[False]*10+[True]*4
    assert all(r['head']==sha and r['machine']==reg['machine'] and r['blender']==reg['blender'] for r in grid)
    confirmed=read('verified.json')
    derived=[];registry=[]
    for i,r in enumerate(grid,2):
        key=r['scene'];t=tickets.get(key);ok=r['certified']=='True'
        assert r['source']==f'reports/renderer-integrated/r14/final2/final/summary.csv:{i}'
        if not ok:
            assert r['ratio']=='' and not (r['result']=='通过')
            continue
        assert r['physical']=='True' and key not in ('film','perfume_glass')
        assert t['clean_ticket']=='True' and t['return_code']=='0' and t['pid']==r['owner']
        assert t['head']==sha and int(t['held_s'])<570
        proof=confirmed[key]
        assert proof['head']==sha and proof['owner']==t['pid'] and proof['scene']==key
        entries=rows(proof['evidence'])
        cy,=[e for e in entries if e['tag']=='cycles']
        sel=[e for e in entries if e['tag']==proof['tag'] and int(e['cap'])==proof['cap']]
        expect={'phone_dark':(365,2027,7919),'speaker_light':(365,2027,7919),'water':(171,353,7919),'volume':(42,)}.get(key,(17431,))
        assert tuple(sorted(int(e['seed']) for e in sel))==tuple(sorted(expect))
        assert len(set(e['raw'] for e in sel))==len(sel)
        for z in [cy,*sel]:
            assert z['head']==sha and z['owner']==t['pid'] and z['clean']=='True' and z['ref']==cy['ref']
            assert z['raw']!=z['ref'] and float(z['ms'])>0 and math.isfinite(float(z['ms']))
            assert 0<=float(z['noise_pct'])<=float(cy['noise_pct'])
            channels=json.loads(z['rgb_pct'])
            assert len(channels)==3 and abs(float(z['bias_pct']))<=2 and max(map(abs,channels))<=3
            assert eq(max(map(abs,channels)),z['worst_pct'])
            assert z['energy_ok']==z['noise_ok']=='True'
        baseline=float(cy['ms']);neo=stat.median(float(z['ms']) for z in sel)
        assert eq(r['ratio'],baseline/neo) and eq(r['neo_ms'],neo) and eq(r['cycles_ms'],baseline)
        def md(k):return stat.median(float(z[k]) for z in sel) if all(z[k] for z in sel) else None
        trace=md('trace');dn=md('denoise')
        derived.append(dict(scene=key,untuned=r['untuned'],owner=r['owner'],configuration=proof['tag'],cap=proof['cap'],
            effective_spp=md('avg_spp'),seed_count=len(sel),cycles_ms=baseline,neo_ms=neo,ratio=baseline/neo,
            target_ms=baseline/10,excess_ms=neo-baseline/10,trace_ms=trace,trace_pct=100*trace/neo if trace else None,
            denoise_ms=dn,cy_noise=float(cy['noise_pct']),worst_neo_noise=max(float(e['noise_pct']) for e in sel),
            worst_abs_bias=max(abs(float(e['bias_pct'])) for e in sel),worst_channel=max(float(e['worst_pct']) for e in sel),
            common_reference=cy['ref'],source=r['source'],build=sha))
        if key in ('phone_dark','speaker_light'):
            for z in [cy,*sel]:
                name='cycles' if z==cy else f"{z['tag']}-{z['cap']}-{z['seed']}"
                q=read('stills/'+key+'/'+name+'/record.json')
                assert q['head']==sha and q['owner']==r['owner'] and q['raw']==z['raw']
                assert digest(q['row']['png'])==q['display']
                registry.append(dict(scene=key,variant=name,seed=z['seed'],effective_spp=z['avg_spp'],png=q['row']['png'],
                                     sha256=q['display'],source=r['source'],build=sha))
    dump('certified.csv',derived)
    if registry:dump('product-png.csv',registry)
    report=read('results.json');assert report['final_build']['commit']==report['suite']['build']==sha
    heroes=report['suite']['scenes']
    assert [h['id'] for h in heroes]==['monster','classroom','spring','junkshop','perfume','phone','barcelona-pavilion','lone-monk','racing-car','scanlands']
    for entry in heroes:
        rec=grid[int(entry['source'].rsplit(':',1)[1])-2]
        assert entry['id']==rec['id'] and entry['build']==sha and entry['untuned']==(rec['untuned']=='True')
        if rec['certified']=='True':
            assert eq(entry['x'],entry['cycles_s']/entry['neo_s']) and eq(entry['x'],rec['ratio'])
            assert eq(entry['cycles_s']*1000,rec['cycles_ms']) and eq(entry['neo_s']*1000,rec['neo_ms'])
        else:assert all(entry[k] is None for k in ('x','cycles_s','neo_s'))
    assert (report['status']=='final')==all(e['x'] is not None for e in heroes)
    assert report['holdout_win']==all(e['x'] is not None and e['x']>1 for e in heroes if e['untuned'])
    assert read('internal.json') is None and not any(r['scene']=='perfume_glass' for r in derived)
    print('Reconciled',len(derived),'certified rows and all ten README IDs. Aggregate withheld.')
if __name__=='__main__':main()
