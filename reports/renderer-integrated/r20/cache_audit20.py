"""Check the opt-in policy in the actual blobs for all isolated builds, including R17."""
from pathlib import Path
import csv,json,subprocess,hashlib
r=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
stages={t['name']:t['tree'] for t in csv.DictReader((r/'stages.csv').open())}
rows=[]
for f in sorted((r/'builds').glob('*.json')):
    doc=json.loads(f.read_text())
    assert doc['tree']==stages[f.stem.removeprefix('physical-')]
    blob=subprocess.check_output(['git','show',doc['tree']+':crates/neoblender-render/src/oidn.rs'])
    lines=[s.strip() for s in blob.decode().splitlines() if 'STILL_EXACT_GUIDES' in s]
    assert not lines or (len(lines)==1 and '== Ok("1")' in lines[0]),lines
    rows.append(dict(stage=f.stem,tree=doc['tree'],blob=sha(blob),policy='explicit-1-only' if lines else 'no feature',binary=(doc.get('binary') or doc['sha256']['gpu_bench'])))
with (r/'reuse.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
print(len(rows),'feature checks')
