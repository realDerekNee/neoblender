"""Build two one-variable control scenes from moving.blend for receiver and blocker checks."""
import sys
from pathlib import Path

import bpy

dest = Path(sys.argv[sys.argv.index("--")+1]).resolve()
dest.mkdir(parents=True, exist_ok=False)
sources = [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
if len(sources) != 1:
    raise ValueError("expected one emitter in moving.blend")
links = sources[0].light_linking
for field in ("receiver_collection", "blocker_collection"):
    old = getattr(links, field)
    if old is None:
        raise ValueError("moving.blend has no " + field)
    setattr(links, field, None)
    bpy.ops.wm.save_as_mainfile(filepath=str(dest/(field+".blend")), copy=True)
    setattr(links, field, old)
