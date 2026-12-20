"""Bring the standalone instanced backend into the candidate only. No default call site."""
from pathlib import Path
import subprocess as sp
p=Path(__file__).resolve().parent
ref=(p/'refs.txt').read_text().splitlines()[-1].split()[1]
d=Path('crates/neoblender-render')
s=d/'src'
def get(path):return sp.check_output(['git','show',f'{ref}:{path}'])
items=sp.check_output(['git','ls-tree','-r','--name-only',ref,'--',str(s/'huge'),str(s/'huge.rs'),str(s/'huge.metal'),str(s/'material_nodes.rs'),str(s/'material_nodes.metal'),str(d/'examples/instanced.rs'),'bench/huge'],text=True).splitlines()
assert not any(Path(k).exists() for k in items)
for k in items:
 a=Path(k)
 a.parent.mkdir(parents=True,exist_ok=True)
 a.write_bytes(get(k))
def edit(file,prev,after):
 a=Path(file);x=a.read_text();assert x.count(prev)==1,(a,prev);a.write_text(x.replace(prev,after))
edit(d/'Cargo.toml','bench-linear = []','''bench-linear = []
huge-scenes = ["dep:serde", "dep:libc", "dep:block2", "dep:dispatch2"]

[[example]]
name = "instanced"
required-features = ["huge-scenes"]'''.replace('''

[[example]]
name = "instanced"
required-features = ["huge-scenes"]''',''))
edit(d/'Cargo.toml','objc2 = "0.6"','''serde = { workspace = true, optional = true }
dispatch2 = { version = "0.3", default-features = false, features = ["block2"], optional = true }
libc = { version = "0.2", optional = true }
block2 = { version = "0.6", optional = true }
objc2 = "0.6"''')
with (d/'Cargo.toml').open('a') as f:f.write('\n[[example]]\nname = "instanced"\nrequired-features = ["huge-scenes"]\n')
edit(s/'lib.rs','pub mod pathtracer;', '''pub mod pathtracer;
#[cfg(all(feature = "huge-scenes", target_os = "macos"))]
pub mod huge;
#[cfg(all(feature = "huge-scenes", target_os = "macos"))]
mod material_nodes;''')
for k in ['buf_with<T: Copy>','system_default_device','fnv1a_128']:
 edit(s/'metal_pt.rs','\nfn '+k+'(', '\npub(crate) fn '+k+'(')
source=get(s/'metal_pt.rs').decode()
body=source.split('pub(crate) fn shading_tables()',1)[1].split('\n}',1)[0]
with (s/'metal_pt.rs').open('a') as f:f.write('\n#[cfg(feature = "huge-scenes")]\npub(crate) fn shading_tables()'+body+'\n}\n')
# Keep their node code and private Metal ABI together. The integrated Metal template lacks the two injection sites.
(s/'huge/base.metal').write_bytes(get(s/'metal_pt.metal'))
edit(s/'huge/instanced/pipeline.rs','include_str!("../../metal_pt.metal")','include_str!("../base.metal")')
# The optional instanced pipeline compiles source. No linked library is built for the older geometry demo.
edit(s/'huge.rs','include_bytes!(concat!(env!("OUT_DIR"), "/huge.metallib"))','&[]')
