"""Ensure none of the seven source .blend files changed between capture and scoring."""
from pathlib import Path
from hashlib import file_digest
import json,csv,sys
sys.path.insert(0,'bench/integrated')
from scene_profile import settings,flag
o=Path(__file__).resolve().parent
rows=[]
for name,source in json.loads((o/'saved-controls.json').read_text()).items():
    p=Path(source['path'])
    with p.open('rb') as f:
        sha=file_digest(f,'sha256').hexdigest()
    assert sha==source['sha256'],name
    controls,depth=settings(source)
    rows.append(dict(scene=name,sha256=sha,blender=source['blender'],view=source['view'],frame_seed=source['seed'],clamp_direct=controls[0],clamp_indirect=controls[1],glossy_filter=controls[2],max_bounces=depth[0],glossy=depth[1],diffuse=depth[2],transmission=depth[3],volume=depth[4],transparent=depth[5],mode='prepared' if name in ('classroom','monster') else flag(source)))
assert len(rows)==7
with (o/'profiles.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print('all',len(rows),'source files valid')
