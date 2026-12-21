"""Recreate a CPU-only comparison against the Metal buffers already captured."""
import sys,subprocess as sp,difflib,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
w=Path('.integrate/rr15')
revision=(root.parent/'revision.txt').read_text().strip()
assert revision==sp.check_output(['git','rev-parse','730e21b4'],text=True).strip()
tree=w/'crop-cpu'
tree.mkdir()
sp.run(['tar','-x','-C',tree],input=sp.check_output(['git','archive',revision,'Cargo.toml','Cargo.lock','crates']),check=True)
name='crates/neoblender-render/src/pathtracer.rs'
source=tree/name
t=source.read_text()
a=t.index('fn exit_layer(');b=t.index('/// Full closure evaluation',a)
section=t[a:b]
assert section.count('l.alpha')==12 and section.count('upper.alpha')==1
patched=section.replace('l.alpha','l.guide_alpha').replace('upper.alpha','upper.guide_alpha')
body=(t[:a]+patched+t[b:]).replace('    alpha: f32,\n    guide_alpha: f32,','''    // Filtered roughness controls the sampling distribution and shape.
    alpha: f32,
    // Intrinsic alpha for layer energy and guides, matching Metal Lobe.intrinsic.
    guide_alpha: f32,''')
diff=difflib.unified_diff(t.splitlines(True),body.splitlines(True),'a/'+name,'b/'+name)
patch=root/'intrinsic-energy.patch'
patch.write_text(''.join('\n' if x==' \n' else x for x in diff))
sp.run(['git','apply','--check',patch],check=True)
sp.run(['git','apply','--directory='+str(tree),patch],check=True)
assert source.read_text()==body
test=(w/'motion-r1/crates/neoblender-render/src/bin/test_window.rs').read_text()
old='[(RenderDevice::Cpu,"cpu"),(RenderDevice::Gpu,"metal")]'
assert test.count(old)==1
fixture=tree/'crates/neoblender-render/src/bin/crop_cpu.rs'
fixture.parent.mkdir(exist_ok=True)
fixture.write_text(test.replace(old,'[(RenderDevice::Cpu,"cpu")]'))
print('Source',hashlib.sha256(body.encode()).hexdigest())
