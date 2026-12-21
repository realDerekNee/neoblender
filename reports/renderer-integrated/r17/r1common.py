from common17 import *
ram=w/'ram-input'
def pick(tag,exe='gpu_bench'):
    if tag not in ('speedR1','auxR1'):return bind(tag,exe)
    assert ram.is_mount() and str(ram)==l.read(w/'ram.json')['path']
    b=l.read(r/'builds'/(tag+'.json'))
    assert b['stage']==tag and b['source'].startswith('0e86a630')
    assert b['parent']==stages['emit' if tag=='speedR1' else 'aux']
    l.binary=ram/tag/'bin'/'gpu_bench'
    assert l.digest(l.binary.parent/exe)==b['sha256'][exe]
    l.head=b['tree']
    return l.binary.parent/exe
def space(mb=770):
    assert ram.is_mount() and shutil.disk_usage(w).free>mb*2**20 and shutil.disk_usage(ram).free>256*2**20
def stock():
    """Use the same l.cycles checks but let Blender select its default pipeline on the R1 speaker."""
    assert l.name=='speaker_light'
    regular=l.launch
    def launch(folder,cmd,env):
        assert env==dict(CYCLES_METAL_SPECIALIZATION_LEVEL=0,CYCLES_METAL_DISABLE_BINARY_ARCHIVES=1)
        assert Path(cmd[0])==l.blender and Path(folder).name=='cycles'
        return regular(folder,cmd,{})
    l.launch=launch
    try:return l.cycles()
    finally:l.launch=regular
def split_pick(tag,exe='gpu_bench'):
    if tag!='speedFc':return pick(tag,exe)
    assert ram.is_mount() and str(ram)==l.read(w/'ram.json')['path']
    b=l.read(r/'builds/speedFc.json')
    assert b['stage']==tag and b['source']=='79a4157bebd7290c5c049b7f1ebcbc71731b3a5c'
    assert b['parent']==l.read(r/'builds/speedR1.json')['tree']
    l.binary=ram/tag/'bin'/'gpu_bench'
    assert l.digest(l.binary.parent/exe)==b['sha256'][exe]
    l.head=b['tree']
    return l.binary.parent/exe

def factor_pick(tag,exe='gpu_bench'):
    assert tag in ('clock','directional','hostOnly','shaderOnly')
    if tag in ('clock','directional'):return bind(tag,exe)
    assert ram.is_mount() and str(ram)==l.read(w/'ram.json')['path']
    b=l.read(r/'builds'/(tag+'.json'))
    assert b['diagnostic_only'] and b['parent']==stages['clock'] and b['source']==stages['directional']
    l.head=b['tree']
    l.binary=ram/tag/'bin'/'gpu_bench'
    assert l.digest(l.binary.parent/exe)==b['sha256'][exe]
    return l.binary.parent/exe

def lazy_pick(tag,exe='gpu_bench'):
    if tag!='lazy':return split_pick(tag,exe)
    assert ram.is_mount() and str(ram)==l.read(w/'ram.json')['path']
    x=l.read(r/'lazy-tree.json')
    b=l.read(r/'builds/lazy.json')
    assert b['tree']==x['tree'] and b['parent']==l.read(r/'builds/speedFc.json')['tree']
    assert b['patch_sha256']==x['hash']==l.digest(r/'lazy-still.patch')
    l.binary=ram/tag/'bin'/'gpu_bench'
    l.head=b['tree']
    assert l.digest(l.binary.parent/exe)==b['sha256'][exe]
    return l.binary.parent/exe
