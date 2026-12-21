from common18 import *
label,_,key=sys.argv[1:]
assert key in ('classroom','monster')
top=start(label)
src=l.from_file(l.o,key)
if not Path(src['path']).exists():src['path']=str(w/'input/classroom/classroom.blend')
assert l.digest(src['path'])==src['sha256']
p=l.launch(top/'inspect',[l.blender,'-b','--factory-startup','-Y','-t','3','--python-exit-code','1','-P',r/'inspect_nodes.py','--',src['path']],{},limit=60)
assert 'PROBE_OK' in p.stdout
print(key,'nodes',p.stdout.count('MAT '),'lights',p.stdout.count('LAMP '))
