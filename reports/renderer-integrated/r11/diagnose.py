"""Run from the integrated worktree after bench/integrated/summary.py."""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import statistics
import sys
sys.path.insert(0, "bench/integrated")
from summary import read_csv, energy_passes

base = Path(__file__).resolve().parent

def save(name, rows):
    if rows:
        with (base/name).open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)

def count(rows,key):
    return sum(x.get(key)=='True' for x in rows)

summary = read_csv(base/'summary.csv')
energy = {r['trial']: r for r in read_csv(base/'linear/energy.csv')}
cases = defaultdict(list)
for f in ['products.csv','water.csv','production.csv']:
    for row in read_csv(base/f):
        scene=row.get('scene','water')
        tag=row['trial'].removeprefix(scene+'-')
        if tag.startswith('cycles'): continue
        cases[(scene,tag.rsplit('-',1)[0])].append(row)
out=[]
for (scene,tag),rows in cases.items():
    linear=[energy.get(r['trial'] if not tag.startswith('neo_') else scene+tag[4:]) for r in rows]
    linear=[r for r in linear if r]
    misses=Counter(k for r in rows for k in r.get('vs_cycles_misses','').split(',') if k)
    out.append(dict(scene=scene,recipe=tag,n=len(rows),ms=statistics.median(float(r['ms']) for r in rows),
              original=count(rows,'original_ok') if 'original_ok' in rows[0] else '',
              display_ok=count(rows,'ok'),linear_n=len(linear),linear_ok=sum(energy_passes(r) for r in linear),
              max_abs_mean_pct=max((abs(float(r['mean_pct'])) for r in linear),default=None),
              max_abs_channel_pct=max((abs(float(r['worst_pct'])) for r in linear),default=None),
              isolated=sum(int(r['isolated']) for r in linear) if linear else None,
              misses_vs_cycles=','.join(f'{k}({v})' for k,v in misses.most_common())))
save('recipes.csv',out)
budget=[]
for r in summary:
    if not r['cycles_s'] or not r['neo_s']: continue
    n,c=float(r['neo_s']),float(r['cycles_s'])
    budget.append(dict(scene=r['scene'],recipe=r['recipe'],qualified=r['qualified'],neo_s=n,cycles_s=c,
                       target_s=c/10,over_target_s=n-c/10))
save('time-diagnostics.csv',sorted(budget,key=lambda r:-r['over_target_s']))
