"""Recompute from two untimed Cycles films. Never import timings or any Neo pixels from another host."""
import hashlib,json,sys,subprocess as sp,csv,math
from pathlib import Path
import numpy as np
from PIL import Image
sys.path[:0]=['bench/production','bench/integrated']
from reference_ladder import validate_streams,inputs,digest,psnr
from scene_profile import from_file,settings,require_saved,require_parts
from score import quality,passes_gate
o=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text())
def output(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
for name in ['classroom','monster']:
    src=Path('.integrate/r11-cross')/name
    report=o/'independent'/name
    z=load(src/'state.json')
    v=z['settings']
    saved=from_file(o,name)
    expected=inputs(name)
    assert expected['source'][:2]==z['inputs']['source'][:2] and expected['blender']==z['inputs']['blender']
    orig=sp.check_output(['git','show','9fd31825:bench/production/cycles.py'])
    assert hashlib.sha256(orig).hexdigest()==z['inputs']['source'][2]
    assert v['blender']==saved['blender']=='5.3.0' and saved['sha256']==expected['source'][0]
    controls,limits=settings(saved)
    assert v['controls']==v['source_controls']==controls and v['applied_profile']=='scene' and v['height']==1080
    assert v['frame']==1 and v['exposure']=={'classroom':0,'monster':0.30000001192092896}[name] and len(v['device'])==1 and 'Apple' in v['device'][0]
    validate_streams(z)
    stream_seeds={i for batch in z['batches'] for i in range(batch['first'],batch['first']+batch['chunks'])}
    n=z['spp']
    assert len(stream_seeds)*32==n*2 and z['complete'] and z['sha256']==digest(src/z['file'])
    pair=np.fromfile(src/z['file'],'<f8').reshape((2,1080,v['width'],3))
    assert np.isfinite(pair).all() and not np.array_equal(*pair)
    paths=[src/f'cycles-{n}-{k}.png' for k in 'AB']
    assert list(map(digest,paths))==z['history'][-1]['png']
    cross=psnr(*paths)
    assert cross>40 and abs(cross-z['history'][-1]['db'])<1e-8
    metrics=dict(source=name,reference_only=True,settings=v,inputs=z['inputs'],source_script_revision='9fd31825',raw_sha256=z['sha256'],width=v['width'],spp_per_side=n,history=z['history'],seeds=sorted(stream_seeds),cross_db=cross,linear_mean=(pair.mean(axis=(1,2,3))/(n/32)).tolist(),saved_depth=limits)
    print(name,'independent',cross,'dB',len(stream_seeds),'unique raw seeds')
    b=Path('target/production')/name/'int11'
    if (b/'cycles_512r.json').exists():
        r=load(b/'cycles_512r.json')
        require_parts(saved,b,r)
        assert r['frame']==v['frame'] and r['blender']==v['blender'] and r['exposure']==v['exposure']
        assert not (stream_seeds&set(r['seeds'])) and len(r['seeds'])==16 and r['width']==v['width']
        assert r['png_sha256']==digest(b/'cycles_512r.png') and r['head']==(o/'revision.txt').read_text().strip()
        assert [digest(b/f'cycles_512r.{i}.linear') for i in range(4)]==r['linear_sha256']
        metrics.update(locals_head=r["head"],local_split_db=psnr(b/'cycles_512r.a.png',b/'cycles_512r.b.png'),local_spp=512,local_seeds=r['seeds'],local_png=r['png_sha256'])
        if (b/'cycles_32.json').exists():
            rows=[]
            for rr in [b/'cycles_32.json',*sorted(b.glob('neo_[0-9]*.json'))]:
                item=load(rr)
                require_saved(saved,r,item)
                assert item['seed'] not in stream_seeds and item['seed'] not in r['seeds']
                log=rr.with_suffix('.log').read_text()
                assert not any(x in log for x in ('DISCARD','GPU Hang','kIOGPU','CPU fallback'))
                img=Image.open(rr.with_suffix('.png')).convert('RGB')
                assert digest(rr.with_suffix('.png'))==item['png_sha256']
                values=[quality(img,Image.open(x)) for x in paths+[b/'cycles_512r.png']]
                if not rows:gate=values
                rows.append(dict(trial=rr.stem,**{n+'_'+k:float(q[j]) for n,q in zip(['A','B','local'],values) for j,k in enumerate(('psnr','ssim','detail'))},all_coordinates=all(passes_gate(q,g) for q,g in zip(values,gate))))
            with (report/'scores.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    output(report/'check.json',metrics)
