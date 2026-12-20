from pathlib import Path
import os,sys,json
sys.path.insert(0,'bench/integrated')
from locked import locked,REPORT
from scene_profile import from_file,require_saved
o=REPORT/'integrated/r10'
d=o/'depth'
saved=from_file(o,'classroom')
job=dict(height=1080,spp=32,ref=True,seed=42,profile='scene',name='classroom',out=str(d))
env=dict(os.environ,CYCLES_METAL_DISABLE_BINARY_ARCHIVES='1',CYCLES_METAL_SPECIALIZATION_LEVEL='0')
cmd=['/Applications/Blender.app/Contents/MacOS/Blender','-b','--factory-startup','-Y','-t','5',saved['path'],'--python-exit-code','3','-P',d/'cycles_counts.py','--',json.dumps(job)]
p=locked(cmd,env=env,text=True,capture_output=True)
(d/'cycles.log').write_text(p.stderr+'\n'+p.stdout)
print('cycles probe',p.returncode,p.stdout[-540:],p.stderr[-345:],flush=True)
p.check_returncode()
r,=[json.loads(l.split(' ',1)[1]) for l in p.stdout.splitlines() if l.startswith('NB_CYCLES_HIST ')]
require_saved(saved,r)
(d/'cycles.json').write_text(json.dumps(r,indent=2)+'\n')
