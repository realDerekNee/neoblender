"""Blender helper. Untimed 256 spp with physical subsets from one fixed Sobol sequence."""
from pathlib import Path
import sys,os,hashlib
source=Path(os.environ['I19_REF_SCRIPT']).resolve()
assert source.name=='project.py' and source.parts[-4:]==('src','bench','huge','project.py')
code=source.read_bytes()
assert hashlib.sha256(code).hexdigest()==os.environ['I19_REF_SOURCE']
script=code.decode()
def once(old,new):
    global script
    assert script.count(old)==1,old
    script=script.replace(old,new)
once('    for spec in job["sweep"].split(","):','''    if (not job['cycles_control'] or job['profile']!='scene' or c.use_denoising or c.use_adaptive_sampling
            or any(v.samples for v in sc.view_layers if v.use) or len([v for v in sc.view_layers if v.use])!=1):
        raise ValueError('subsets require one unmodified raw layer')
    for part,spec in enumerate(job["sweep"].split(",")):''')
once('        for _ in range(count):','''        slot = (part%8)*32
        if spp!=256 or seed not in (233,9941) or count!=1:
            raise ValueError('unexpected reference subset')
        c.use_sample_subset=True
        c.sample_subset_length=32
        c.sample_offset=slot
        sc.update_tag()
        bpy.context.view_layer.update()
        def verify_subset():
            if not c.use_sample_subset or c.sample_subset_length!=32 or c.sample_offset!=slot or c.seed!=seed or c.samples!=256 or c.use_adaptive_sampling or c.use_denoising:
                raise ValueError('subset controls changed')
        verify_subset()
        for _ in range(count):''')
once('            elapsed = (time.perf_counter() - t) * 1000','''            verify_subset()
            print('SUBSET',seed,c.samples,c.sample_offset,c.sample_subset_length,flush=True)
            elapsed = (time.perf_counter() - t) * 1000''')
once('        result = bpy.data.images["Render Result"]','''        stem=dest / f"p{slot}-{spp}-{seed}"
        result = bpy.data.images["Render Result"]''')
# Resolve bridge imports identically to invoking the original through Blender.
sys.path.insert(0,str(source.parent))
exec(compile(script,str(source),'exec'),dict(__file__=str(source),__name__='__main__'))
