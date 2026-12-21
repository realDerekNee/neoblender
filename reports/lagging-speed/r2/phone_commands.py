"""Audit same-seed phone logs. Durations here never replace a render wall clock."""
from pathlib import Path
import csv
import re
from statistics import median
import sys

report = Path(__file__).resolve().parent
data = Path(sys.argv[1]).resolve()
rows = []
for group in ['library','exact','direct','shift']:
    inputs = sorted((data/group/'h').glob('[ABC]*/log'))
    assert len(inputs) == (18 if group in ('library','exact') else 12)
    signatures = {}
    for p in inputs:
        t = p.read_text()
        assert not re.search('tracking camera-visible emitters|specialized directional|packed directional|Metal retry', t)
        names = re.findall(r'hb: metal wf .+?batch (\d+), adapt ([0-9.]+)', t)
        config = re.findall(r'nb: (?:trace preset|transport reference)=.*', t)
        commands = re.findall(r'nb: commands n=(\d+) p50=([0-9.]+) p99=([0-9.]+) max=([0-9.]+)', t)
        kernel = re.findall(r'hb: gpu kernel +([0-9.]+) ms \((\d+) command buffers, (\d+) spp each\)', t)
        render = re.findall(r'hb: gpu render +([0-9.]+) ms', t)
        lib, = re.findall(r'hb: metal library ([0-9.]+) ms', t)
        active = re.findall(r'nb: active (\d+)/(\d+) after (\d+)', t)
        assert len(commands)==len(kernel)==len(render)==len(names)==4
        assert len(active)==32 and len(config)==8
        seed=p.parent.name.split('-')[-1]
        signature=(names,config,active)
        assert signature == signatures.setdefault(seed,signature)
        for idx, ((count,p50,p99,peak),(elapsed,n,spp),end) in enumerate(zip(commands,kernel,render)):
            assert count==n=='44' and spp=='4'
            rows.append(dict(batch=group,run=p.parent.name,version=p.parent.name[0],seed=seed,
                frame=idx,library_ms=lib if idx==0 else '',commands=int(count),spp_per_batch=int(spp),
                gpu_ms=float(elapsed),gpu_render_ms=float(end),p50_ms=p50,p99_ms=p99,peak_ms=peak,
                render_minus_gpu_ms=round(float(end)-float(elapsed),4)))
    for version in sorted({p.parent.name[0] for p in inputs}):
        series = [r for r in rows if r['batch']==group and r['version']==version]
        print(group,version,'library',round(median(float(r['library_ms']) for r in series if r['frame']==0),2),
              'GPU time by render',*[round(median(r['gpu_ms'] for r in series if r['frame']==i),2) for i in range(4)],
              'median process median',round(median(median(r['gpu_ms'] for r in series if r['frame']>0 and r['run']==key)
                                                   for key in set(r['run'] for r in series)),2),
              'render minus gpu, hot', round(median(r['render_minus_gpu_ms'] for r in series if r['frame']>0),2))
with (report/'phone-commands.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f, fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
