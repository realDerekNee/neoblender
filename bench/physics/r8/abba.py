"""Compare two executables in one FIFO lease. Ignore cold frame only for per-frame data."""
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

checkout, source, dest, r7, r8 = [Path(v).resolve() for v in sys.argv[1:6]]
sys.path.insert(0, str(checkout / 'bench/material_nodes'))
import animation
import render
import sequence_speed

if animation.lease() or int(Path(os.environ['NB_BENCH_LOCK']).read_text()) != os.getppid():
    raise RuntimeError("Missing parent FIFO lease")
dest.mkdir(parents=True, exist_ok=False)
rows = []
for i, (version, program) in enumerate((('r7', r7), ('r8', r8), ('r8', r8), ('r7', r7))):
    animation.BINARY = render.BINARY = program
    target = dest / str(i)
    sequence_speed.measure(source, target, '1', 1)
    samples = json.loads((target / 'samples.json').read_text())
    assert len(samples) == 48
    assert all(r['binary_sha256'] == hashlib.sha256(program.read_bytes()).hexdigest() for r in samples[:1])
    rows.extend(dict(revision=version, block=i, **r) for r in samples)
with (dest / 'speed.csv').open('w') as f:
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
out = []
for kind in ['graph','fixed']:
    for k in ['trace_ms','ms','batch_ms']:
        def data(tag):
            return [r[k] for r in rows if r['revision']==tag and r['kind']==kind and r['cold']==(k=='batch_ms')]
        a,b=[statistics.median(data(tag)) for tag in ('r7','r8')]
        out.append(dict(kind=kind, metric=k, n_per_version=len(data('r7')), r7=a, r8=b, time_ratio=b/a))
print(out,flush=True)
(dest/'speed.json').write_text(json.dumps(out,indent=2)+'\n')
