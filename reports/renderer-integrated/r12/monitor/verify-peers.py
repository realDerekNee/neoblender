"""Reconcile the separate CPU diagnostic receipts, not credit any reference time."""
from pathlib import Path
import csv,json,hashlib
d=Path(__file__).resolve().parent
src=d.parents[2]/'caustics/glass/r7/product6/1920/whisky/cycles'
assert src.is_dir()
z=sorted({(x['owner'],x['stage'],x.get('seed',0),x['pid']) for x in map(json.loads,(d/'quality-peers.jsonl').read_text().splitlines())})
with (d/'quality-peers.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['owner','stage','seed','pid','receipt','verified'])
    for owner,stage,seed,pid in z:
        p=src/(stage+'.json')
        if stage.startswith('filmcaskcpu') and p.is_file():
            raw=p.read_bytes()
            r=json.loads(raw)
            assert r['cpu_only'] is True and r['device']=='cpu' and not r['gpus'] and r['timing_eligible'] is False and r['seed']==seed and r['threads']==4
            w.writerow([owner,stage,seed,pid,hashlib.sha256(raw).hexdigest(),'CPU'])
        else:
            w.writerow([owner,stage,seed,pid,'','CPU script, no timing'])
print(len(z),'peer/lease associations')
