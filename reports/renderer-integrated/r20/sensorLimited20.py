"""Safety-only native tile variant for the separate visibility diagnostics. No headline timing."""
from pathlib import Path
p=Path(__file__).resolve().with_name('sensorCycles20.py')
code=p.read_text()
assert code.count('c.tile_size = 512')==1 and code.count('assert c.tile_size == 512')==2
code=code.replace('if is_ref:\n    c.use_denoising',"""if hasattr(c,'use_auto_tile'):c.use_auto_tile=True
c.tile_size = 384
assert c.tile_size == 384 and getattr(c,'use_auto_tile',True)
if is_ref:
    c.use_denoising""")
code=code.replace('c.tile_size = 512','c.tile_size = 384').replace('c.tile_size == 512','c.tile_size == 384')
code=code.replace('        if is_ref:assert c.tile_size == 384',"        assert c.tile_size == 384 and getattr(c,'use_auto_tile',True)")
assert code.count('assert c.tile_size == 384')==3
exec(compile(code,str(p),'exec'),dict(__file__=str(p),__name__='__main__'))
