"""Re-tabulate only returned project tickets from raw logs and verified rows. No rendering."""
from pathlib import Path
from statistics import median
import csv, json, hashlib, math, sys
D=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def sha(p):
    with p.open("rb") as fp:return hashlib.file_digest(fp,"sha256").hexdigest()
def save(name,items):
    if not items:return
    with (D/name).open("w") as out:
        writer=csv.DictWriter(out,fieldnames=items[0].keys(),lineterminator='\n');writer.writeheader();writer.writerows(items)

def projects():
    ledger=load(D/'registry.json')
    q=(D/'queue.log').read_text().splitlines()
    rows=[];pics=[];samples=[]
    for d in sorted((D/'huge').iterdir()):
        key=d.name
        assert key in ledger["suite"]
        file=D/(key+'-trials.csv')
        if not file.exists():continue
        receipt=load(D/f'lease-{key}.json')
        assert any(s.endswith(f' RETURN {key} 0') for s in q)
        assert receipt['head']==ledger['head'] and receipt['exclusive'] is True
        with file.open() as handle:trials=list(csv.DictReader(handle))
        for row in trials:
            assert row['head']==ledger['head'] and row['owner']==receipt['owner'] and row['clean']=='True'
        cy,=[r for r in trials if r['tag']=='cycles']
        controls=load(d/'cycles/result.json')['result']['transport']
        assert load(d/'ref/result.json')['result']['transport']==controls
        main=load(d/'timed.json')
        peaks=[load(p)['peak'] for p in d.glob('*/result.json')]
        observed=[max(x[i] for x in peaks)/2**30 for i in (0,1)]
        source=load(d/'route.json')
        for record in trials:
            if record==cy:continue
            cap=int(record['cap'])
            suffix='' if cap==main['cap'] else f'-{cap}'
            pair=load(d/f'timed{suffix}.json')
            assert pair['head']==ledger['head'] and not pair['preflight_only'] and pair['clean']
            t=load(d/f'trace{suffix}/result.json')['result']
            assert pair['backend']==record['tag']==source['backend'] and source['source']==pair['source']['sha256']
            hot,base=median(pair['ms'][1:]),median(pair['cy_ms'][1:])
            assert math.isclose(hot,float(record['ms'])) and math.isclose(base,float(cy['ms']))
            trace=median(t['trace_ms'][1:]); other=hot-trace
            qualified=all(r['noise_ok']=='True' and r['energy_ok']=='True' for r in (cy,record))
            post=d/('post'+suffix)
            for log in (d/'cycles',d/'ref'):
                assert 'INTEGRATED_SEED_END ' in (log/'run.log').read_text()
            assert record['ref']==cy['ref'] and sha(post/'2.rgb')==record['raw']
            assert sha(d/'cycles/32-17431.rgb')==cy['raw']
            phase1=phase0=handoff=post_ms=wait=None
            if record['tag']=='instanced':
                # resolve_ms is the whole phase-1 command buffer including film reconstruction.
                phase1=median(t['resolve_ms'][1:])
                phase0=trace-phase1
                handoff=median(t['handoff_ms'][1:])
                wait=median(t['ms'][1:])-trace
                post_ms=median([it['ms'] for it in load(post/'result.json')['result']['rows'][1:]])
                assert len(t['ms'])==3 and abs(hot-phase0-phase1-handoff-post_ms-wait)<1e-5
                settings=load(post/'result.json')['result']
                for field in ('look','view'):
                    assert settings[field]==controls[field]
                if not controls['compositor']:
                    for field in ('frame','camera','gamma','exposure'):
                        assert settings[field]==controls[field]
                scene_png=post/'2.png'
                ctrl_png=d/'cycles/32-17431.png'
                if scene_png.is_file() and ctrl_png.is_file() and qualified:
                    pics.append(dict(scene=key,frame=controls['frame'],size='x'.join(map(str,controls['res'])),
                        view=controls['view'],look=controls['look'],cycles_png=str(ctrl_png),cycles_sha256=sha(ctrl_png),
                        neo_png=str(scene_png),neo_sha256=sha(scene_png),cycles_s=base/1000,neo_s=hot/1000,build=ledger['head']))
            fields=['max_bounces','diffuse_bounces','glossy_bounces','transmission_bounces','transparent_max_bounces','volume_bounces',
                    'sample_clamp_direct','sample_clamp_indirect','blur_glossy']
            samples.append(dict(scene=key,cap=cap,backend=pair['backend'],frame=controls['frame'],camera=controls['camera'],width=controls['res'][0],
                                height=controls['res'][1],seed=pair['seed'],**{k:controls[k] for k in fields},
                                cycles_denoise=controls['use_denoising'],neo_denoise=t.get('denoiser','-'),
                                view=controls['view'],look=controls['look'],gamma=controls['gamma'],exposure=controls['exposure'],
                                input_sha256=source['source'],reference=record['ref'],build=ledger['head']))
            rows.append(dict(scene=key,cap=cap,backend=pair['backend'],owner=pair['owner'],first_cycles_ms=pair['cy_ms'][0],first_neo_ms=pair['ms'][0],
                hot_cycles_ms=base,hot_neo_ms=hot,trace_ms=trace,trace_share_pct=100*trace/hot,
                denoise_ms=median(t['denoise_ms'][1:]) if t.get('denoise_ms') else None,non_trace_ms=other,
                trace_shade_ms=phase0,visibility_film_phase1_ms=phase1,submit_wait_ms=wait,handoff_ms=handoff,output_ms=post_ms,
                goal_ms=base/10,gap_ms=hot-base/10,noise_cycles=cy['noise_pct'],noise_neo=record['noise_pct'],
                bias_neo=record['bias_pct'],worst_neo=record['worst_pct'],noise_energy_ok=qualified,
                working_gib=observed[0],with_compiler_gib=observed[1],export_gib=load(d/'end.json')['bytes']/2**30,build=ledger['head']))
    save('projects.csv',rows);save('controls.csv',samples);save('paired-png.csv',pics)
    for r in rows:print(r['scene'],r['cap'],r['noise_energy_ok'],*[round(r[k],2) for k in ['hot_cycles_ms','hot_neo_ms','trace_share_pct','with_compiler_gib']])
if __name__=='__main__':projects()
