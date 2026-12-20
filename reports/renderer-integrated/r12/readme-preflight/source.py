"""Read only the original files, never the scene-library conversion outputs."""
from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent
root=p.parents[3]/'.scene-library/dl'
assert root.is_dir()
v={}
for key in ['barcelona-pavilion','lone-monk','racing-car','scanlands','spring','junk-shop']:
    scene,=sorted((root/key).rglob('*.blend'))
    with scene.open('rb') as fd: digest=hashlib.file_digest(fd,'sha256').hexdigest()
    v[key]=dict(source=str(scene.relative_to(root)),sha256=digest,size=scene.stat().st_size)
    print(key,scene.stat().st_size,digest[:12])
if (p/'sources.json').exists():assert v==json.loads((p/'sources.json').read_text())
else:(p/'sources.json').write_text(json.dumps(v,indent=2)+'\n')
