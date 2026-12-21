"""Prepare the ordinary test root in the isolated R17 proposal."""
from pathlib import Path
import sys,subprocess as sp,os
r=Path(__file__).resolve().parent
v=Path('.integrate/rr15').resolve()
w=v.with_name('rr17')
src=w/'src'
root=Path.cwd()
assert root.name=='nb-integrated-r4'
tree=(w/'current').read_text().strip()
assert tree==(r/'stages.csv').read_text().splitlines()[-1].split(',')[-1]
for path in ['interop/three/node_modules','target/release/hbprobe','target/release/libnbmesh.dylib','.integrate/bpy-python','.integrate/pydeps']:
    target=src/path
    if not (root/path).exists():continue
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():target.symlink_to(root/path)
    assert target.resolve()==(root/path).resolve()
for rd in [3,10,12,13]:
    path='reports/video-10x/round'+str(rd)
    sp.run(['git','diff','--quiet',tree,'HEAD','--',path],check=True)
    if (root/path).exists():
        target=src/path
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():target.symlink_to(root/path)

for folder in ['reports/renderer-core','reports/renderer-caustics','reports/caustics']:
    if (root/folder).is_dir():
        sp.run(['git','diff','--quiet',tree,'HEAD','--',folder],check=True)
        dest=src/folder
        if not dest.exists():dest.symlink_to(root/folder)
        assert dest.resolve()==root/folder

for file in ['instanced','production','gpu_bench','volume_ir','volume_frames']:
    dest=src/'target/release/examples'/file
    dest.parent.mkdir(parents=True,exist_ok=True)
    target=w/'bin/aux'/file
    if not dest.exists():dest.symlink_to(target)
    assert dest.resolve()==target and target.exists()
