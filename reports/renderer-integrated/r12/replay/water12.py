"""Native same-scene linear reference for the water trial. Four independent subranges, one ticket."""
import sys,os,json,time
from pathlib import Path
sys.path.insert(0,"bench/integrated")
from locked import WORK,REPORT,locked,ROOT
from stills import BLENDER, digest
from scene_profile import from_file
from product_controls import check
if os.getenv('R12_UNSCORED')=='1':
    from nonscore12 import validation as locked
folder=REPORT/'integrated/r12'
dst=folder/'reference/water'
dst.mkdir(parents=True,exist_ok=False)
saved=from_file(folder,'water')
src=Path(saved['path'])
assert digest(src)==saved['sha256']
for stage in ['chunk0','chunk2048','chunk4096','chunk6144','combine']:
    print(time.ctime(),stage)
    job=locked([BLENDER,'-b','--factory-startup','-Y',src,'--python-exit-code','1','-P','bench/caustics/cycles.py','--','water',dst,stage,str(dst),'scene'],capture_output=True,text=True,env=dict(os.environ,CAUSTICS_REFERENCE_SEED='117'))
    (dst/(stage+'.log')).write_text(job.stderr+'\n'+job.stdout)
    job.check_returncode()
    row,=[json.loads(line[4:]) for line in job.stdout.splitlines() if line.startswith('ROW ')]
    check(row['transport'],saved)
    assert row['device']=='metal' and row['seed']==117 and len(row['gpus'])==1 and row['gpus'][0].startswith('Apple M4 Pro')
    (dst/(stage+'.json')).write_text(json.dumps(row,indent=2))
(dst/'receipt.json').write_text(json.dumps(dict(source=digest(src),head=(folder/'revision.txt').read_text().strip(),files={f.name:digest(f) for f in dst.iterdir() if f.is_file()}),indent=2))
