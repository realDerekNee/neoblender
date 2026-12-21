from common16 import *
import subprocess as sp
from split14 import cross
from production14 import route
for project in ('monster','classroom'):
    result=cross(project)
    print(project,str(result)[:106])
exp={}
for name in stages:
    k=sp.check_output(['git','rev-parse',stages[name]+':bench/production'],text=True).strip()
    assert l.digest('target/release/libnbmesh.dylib')==l.digest(w/'bin'/name/'libnbmesh.dylib')
    sp.run(['git','diff','--quiet',stages[name],'--','bench/huge','bench/integrated','bench/first_frame','interop/web'],check=True)
    if k in exp: continue
    exp[k]=name
    source_path=w/'tree'/name
    if not (source_path/'bench/production').exists():
        source_path.mkdir(parents=True,exist_ok=True)
        sp.run(['tar','-xf','-','-C',source_path],input=sp.check_output(['git','archive',stages[name],'bench/production','interop/web']),check=True)
    source_path=source_path/'bench/production'
    for mod in ('height_fields','run','capture_finish13'):
        sys.modules.pop(mod,None)
    sys.path.insert(0,str(source_path))
    import height_fields
    assert Path(height_fields.__file__).parent==source_path
    import capture_finish13
    assert capture_finish13.finish==height_fields.finish
    sys.path.insert(0,str(source_path))
    from run import require_panoramas,light_proposal
print(exp)
