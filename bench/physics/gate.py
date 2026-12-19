"""Exit nonzero on any failed check. Use an existing run folder or a fresh core HEAD."""
import sys
from score import work,metrics,save
from build import build
from run import run
if len(sys.argv)==1:
    build('candidate')
    run('candidate','acceptance')
    folder=work/'acceptance/candidate'
else:
    from pathlib import Path
    folder=Path(sys.argv[1])
rows=metrics(folder)
if len(rows)!=45: raise ValueError('gate requires the full suite')
save(work/'gate.csv',rows)
failed=[r for r in rows if not r['passed']]
for r in failed:print(r['check'],r['value'],r['unit'],'limit',r['limit'])
print(len(rows)-len(failed),'/',len(rows))
sys.exit(int(bool(failed)))
