"""Standalone process shim. Limit native Cycles tile dimensions before any render."""
from pathlib import Path
import sys,os,hashlib,json
import bpy
script=Path(os.environ['R21_CAMERA']).resolve()
assert script==Path('.integrate/rr21/src/bench/huge/project.py').resolve()
source=script.read_text()
assert hashlib.sha256(source.encode()).hexdigest()==os.environ['R21_CAMERA_HASH']
assert bpy.app.build_hash==b'02f0899d78e3'
def install_limit(c):
    prev=c.tile_size
    auto=getattr(c,'use_auto_tile',None)
    if auto is not None:c.use_auto_tile=True
    c.tile_size=256
    assert c.tile_size==256 and getattr(c,'use_auto_tile',True)
    print('R21_NATIVE_LIMIT',json.dumps({'original':prev,'auto':auto,'tile':c.tile_size}),flush=True)
def record(c,phase):
    assert c.tile_size==256 and getattr(c,'use_auto_tile',True)
    assert c.device=='GPU'
    print('R21_NATIVE_TILE',json.dumps([phase,c.tile_size,c.samples,c.seed]),flush=True)
# The Blender settings are attached once after project load and rechecked at every sample sweep.
pre='    c.device = "CPU" if cpu_proof else "GPU"'
before='            if bpy.ops.render.render() != {"FINISHED"}:'
after='            if [r.compositor_device, r.compositor_precision] != configured:'
for s in (pre,before,after):assert source.count(s)==1,s
source=source.replace(pre,pre+'\n    install_limit(c)').replace(before,"            record(c,'start')\n"+before).replace(after,"            record(c,'done')\n"+after)
exec(compile(source,str(script),'exec'),dict(__name__='__main__',__file__=str(script),install_limit=install_limit,record=record))
