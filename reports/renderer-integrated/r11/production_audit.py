"""Preserve real-scene controls and actual timings separately from certification."""
import csv, hashlib, json, statistics, sys, shutil
from pathlib import Path
sys.path.insert(0, 'bench/integrated')
from scene_profile import from_file, require_saved, require_parts

out=Path(__file__).resolve().parent
runs=[]
log=[]
def read(p):
    return json.loads(p.read_text())

for name in ('classroom','monster'):
    folder=Path('target/production')/name/('int'+out.name[1:])
    if not (folder/'cycles_32.json').exists():
        continue
    dst=out/'production'/name
    dst.mkdir(exist_ok=True,parents=True)
    control=read(folder/'cycles_32.json')
    saved=from_file(out,name)
    require_saved(saved,control)
    reference=folder/'cycles_512r.json'
    parts=[read(f) for f in sorted(folder.glob('cycles_512r.p*.json'))]
    if reference.exists():
        require_parts(saved,folder,read(reference))
        assert len(parts)==4
    for i,p in enumerate(parts):
        require_saved(saved,control,p)
        assert p['part']==i and p['ref'] and p['spp']==32 and len(p['seeds'])==p['chunks']==4
    seeds=[v for p in parts for v in p['seeds']]
    assert len(seeds)==len(set(seeds))
    for tag in ['cycles_32'] + sorted(p.stem for p in folder.glob('neo_[0-9]*.json')):
        path=folder/(tag+'.json')
        if not path.exists(): continue
        r=read(path)
        require_saved(saved,control,r)
        if reference.exists(): require_saved(saved,read(reference),r)
        assert r['height']==1080 and r['width']==control['width']
        assert not r['ref'] and len(r['ms'])==3 and len(set(r['seeds']))==1 and r['seed'] not in seeds
        assert r['device']=='metal' if tag.startswith('neo') else 'Apple M4 Pro' in str(r['device'])
        def med(key): return statistics.median(r[key][1:])/1000 if key in r else ''
        runs.append(dict(scene=name,trial=tag,device=r['device'],profile=r['applied_profile'],controls=r['controls'],depth=r["path_limits"],width=r['width'],height=r['height'],seeds=r['seeds'],parts=len(parts),raw_spp=32*len(seeds),first_s=r['ms'][0]/1000,hot_s=med('ms'),trace_s=med('trace_ms'),denoise_s=med('denoise_ms')))
    for f in sorted(folder.iterdir()):
        if f.name.startswith("neo_") and not f.with_suffix(".json").exists(): continue
        if not f.is_file() or not f.name.startswith(('cycles_','neo_','capture_','integrated_energy_')):continue
        if f.name.endswith('.png') and not f.with_suffix('.json').exists() and not f.name.startswith('cycles_512r.'): continue
        if f.suffix=='.linear':
            log.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f))
        elif f.suffix in {'.json','.log','.png'}:
            shutil.copy2(f,dst/f.name)
if runs:
    with (out/'production-timing.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=runs[0].keys())
        w.writeheader()
        w.writerows(runs)
    (out/'production-linear.sha256').write_text('\n'.join(log)+'\n')
