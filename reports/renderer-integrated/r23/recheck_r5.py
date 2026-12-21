"""Recompute evidence from lagging-speed R5 without launching a renderer.

Run from an integration checkout with the R5 git object available.
Only recorded hashes are checked. This is not a new image or clock measurement.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import median
from subprocess import check_output

REV = '13219193d4d25fe90b28029842c35ae993c43a46'
OUT = Path(__file__).resolve().parent
digests = {}


def fetch(name):
    payload = check_output(['git', 'show', REV+':reports/lagging-speed/r5/'+name])
    digests[name] = hashlib.sha256(payload).hexdigest()
    return list(csv.DictReader(io.StringIO(payload.decode())))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def key(row):
    return row['ticket'], row['phase'], row['seed']


pairs, change, cold, normal = [], [], [], []
for table in ('matched','matched-cold'):
    cases = fetch(table+'.csv')
    hist = fetch(table+'-camera.csv')
    clock = table == 'matched-cold'
    features = {'A':'1111','B':'1111'} if clock else {'A':'0000','B':'1000','C':'1000','D':'1111'}
    groups = sorted(set(map(key,cases)))
    require(len(groups) == (4 if clock else 6), 'missing seed or cache state')
    for ticket, phase, seed in groups:
        raw = [row for row in cases if key(row)==(ticket,phase,seed)]
        arms = {row['arm']:row for row in raw}
        require(len(arms)==len(raw) and {k:r['features'] for k,r in arms.items()}==features,'wrong features')
        base = arms['A']
        for tag, sample in (('embedded','B'),) if clock else (('simple','B'),('embedded','C')):
            prev = arms['B'] if sample=='C' else base
            curr = arms[sample]
            require(prev['embedded']=='False' and prev['source'] and not prev['libs'], 'need source arm')
            require((curr['embedded'],bool(curr['libs']),bool(curr['source'])) ==
                    (('True',True,False) if tag=='embedded' else ('False',False,True)), 'compiler')
            for name in ('neo','neo_png','reference','cycles','cy_png','ref_png'):
                require(re.fullmatch('[0-9a-f]{64}',curr[name]) and curr[name]==prev[name], name+' mismatch')
            require(all(curr[k]==prev[k] for k in ('target','cap','spp','cy_bin','cy_log','order')), 'unpaired')
            def camera(arm):
                rows = sorted((r for r in hist if key(r)==key(curr) and r['arm']==arm), key=lambda r:r['call'])
                require(len(rows)==(1 if clock else 3), 'missing histograms')
                return [{k:v for k,v in r.items() if k.startswith('spp') or k in
                         ('pilot','target','cap','mean','call')} for r in rows]
            require(camera(prev['arm'])==camera(sample),'camera mismatch')
            pairs.append(dict(ticket=ticket,phase=phase,seed=seed,test=tag,source=prev['arm'],candidate=sample,
                              flags=curr['features'],linear_sha256=curr['neo'],png_sha256=curr['neo_png'],
                              cy_sha256=curr['cycles'],reference_sha256=curr['reference'],spp=curr['spp']))
        if clock:
            cold.append(arms['B'])
        else:
            change.append(100*(float(arms['B']['trace_hot'])/float(base['trace_hot'])-1))
            normal.append(arms['C'])

boxes = [x for x in fetch('matched-boxes.csv') if x['arm']=='C']
require(len(boxes)==72 and all(sum(key(x)==key(y) for x in boxes)==12 for y in normal),'detail coverage')
def sharp(r):
    n,c,e = map(int,(r['neo_dot'],r['cycles_dot'],r['reference_dot']))
    require(e>0,'flat reference')
    return 50*n>=50*c-e or 10*n>=9*e


def bounds(rows, column):
    xs=[float(r[column]) for r in rows]
    return [min(xs),median(xs),max(xs)]


summary = dict(evidence='MacBook M4 Max R5 only, no R23 measurements',source=REV,inputs=digests,
               simple_pairs=len(change),library_pairs=len(normal),cold_all_options_pairs=len(cold),
               simple_median_trace_change_pct=median(change),new_flags_ambient_first_ms=bounds(normal,'neo_first'),
               all_flags_cold_neo_ms=bounds(cold,'neo_first'),all_flags_cold_cycles_ms=bounds(cold,'cy_first'),
               speaker_samples=bounds(normal,'spp'),speaker_noise_pct=bounds(normal,'neo_noise'),
               cycles_noise_pct=bounds(normal,'cy_noise'),
               noise_pass=sum(float(r['neo_noise'])<=float(r['cy_noise']) for r in normal),
               display_pass=sum(int(r['neo_sse'])<=int(r['cycles_sse']) for r in boxes),
               projection_pass=sum(sharp(r) for r in boxes))
with (OUT/'r5-proof.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(pairs)
(OUT/'r5-check.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
