import sys,re,subprocess as sp,json,difflib
from pathlib import Path
root=Path('../../neoblender-renderer/integrated/r12');i,fmt,sel=sys.argv[1:4]
folder=root/f'conflicts-{i}';paths=json.loads((folder/'blocks.json').read_text())
for k,f in enumerate(paths):
 s=Path(f).read_text()
 if not (folder/f'{k}.orig').is_file():(folder/f'{k}.orig').write_text(s)
 s=(folder/f'{k}.orig').read_text()
 for j,m in enumerate(re.finditer(r'^<<<<<<< .*?\n(.*?)^=======\n(.*?)^>>>>>>> .*?\n',s,re.S|re.M)):
  key=f'{k}.{j}'
  if sel!='*' and str(k) not in sel.split(',') and key not in sel.split(','):continue
  if not j:print(f)
  a,b=m.groups()
  c=lambda x:' '.join(x.split())
  ds=list(difflib.unified_diff(a.splitlines(),b.splitlines(),n=0,lineterm=''))[2:]
  if fmt=='short':
    print(key, s.count('\n',0,m.start())+1,len(a.splitlines()),len(b.splitlines()),'|', c(' '.join(q[1:] for q in ds if q.startswith('-')))[:54],'|',c(' '.join(q[1:] for q in ds if q.startswith('+')))[:64])
  elif fmt=='diff':
    print(key,'\n'+'\n'.join(x for x in ds if not x.startswith('@@')))
  else:
    print(key,s[:m.start()].splitlines()[-1],m[0][13:-42],s[m.end():].splitlines()[:1])
