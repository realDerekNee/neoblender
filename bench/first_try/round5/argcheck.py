from render import *
from pack5 import write
import re
cases={
 'hex':'a=cube(1)|mat(color=#3af)',
 'material':'a=cube(1)|mat(#286388)',
 'legacy':'a=cube(1)|mat("matte_plastic",color=#286388)',
 'texture':'a=cube(1)|mat("gold",roughnes=.4,tex="woood")',
 'malformed':'a=cube(1)|mat("gold",color="#12zz34")',
 'power':'light_area("key",pos=(2,-2,3),target=(0,0,0),irradiance=3)',
 'named':'a=cube(1)|mat("matte_plastic",color=#walnut)',
}
def probe(arm,case,code):
 d=P('args')/arm;d.mkdir(parents=True,exist_ok=True)
 src=d/(case+'.nb')
 src.write_text(code+'\n')
 env=dict(os.environ,NB_ADAPTIVE='0',RAYON_NUM_THREADS='2',OMP_NUM_THREADS='1',NB_OIDN='0',NB_CACHE_DIR=str(root/'cache'),NB_DEVICE='cpu',NEOBLENDER_LIVE='off')
 with (root/'lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  p=subprocess.run([arm+'/neoblender','eval',str(src),'--lint','--json','--device','cpu'],env=env,capture_output=True,text=True,timeout=30)
 f=d/(case+'.json')
 f.write_text(p.stdout)
 try:r=json.loads(p.stdout)
 except Exception: return [case,arm,code,0,'no JSON',str(p.stderr)[:200]]
 msg=r.get('error',{}).get('message','-')
 return [case,arm,code,int(r.get('ok',False)),msg,json.dumps(r.get('warnings',[]))]
if __name__=='__main__':
 table=[['case','arm','source','ok','message','warnings']]
 for case,code in cases.items():
  for arm in ('old','retained'):
   row=probe(arm,case,code)
   print(case,arm,row[3],row[4][:105],row[5][:85])
   table.append(row)
   if arm=='retained' and case=='power':
    repair=row[4].split('e.g. ')[1].split('. Irradiance')[0]
    fixed=probe(arm,'repaired',repair)
    assert fixed[3]==1, fixed
    table.append(fixed)
 write('argument-proof.tsv',table)
