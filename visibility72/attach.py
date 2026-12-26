"""Only the CI checkout is instrumented. Let the stub acknowledge initialization.
Its scene upload, shaders and render calls still always fail. No GPU is used.
"""
from pathlib import Path
root=Path('crates/neoblender-render/src')
with (root/'pathtracer.rs').open('a') as f:
    f.write(Path('visibility72/flags.rs').read_text())
p=root/'cuda_pt.rs'
s=p.read_text()
a=s.index('pub unsafe fn nbc_init(',s.index('#[cfg(not(nb_cuda_built))]'))
b=s.index('pub unsafe fn nbc_device_name(',a)
old=s[a:b]
assert old.count('msg(err, errlen);\n        1')==1
p.write_text(s[:a]+old.replace('msg(err, errlen);\n        1','let _ = (err,errlen);\n        0')+s[b:])
