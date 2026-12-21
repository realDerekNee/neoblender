"""Audit every full call, including one-draw cache tests. No cumulative stage times."""
from detail import *
import re,functools
sha=functools.lru_cache(None)(sha)
def jsonfile(p):return json.loads(p.read_bytes())
def receipt(d,k):
 check=[json.loads(t)for t in (d/'receipts.jsonl').read_text().splitlines() if json.loads(t)['ticket']==k]
 assert [r['phase'] for r in check]==['start','end','accept']and not any(r['other']for r in check)
 t,=[float(row.split()[4])for row in (d/'tickets.log').read_text().splitlines()if ' end '+k+' 'in row]
 assert 0<t<600
 return t
def draw(f):
 a=jsonfile(f/'stats.json');q=jsonfile(f/'request.json');o=(f/'log').read_text(errors='replace')
 assert str(a['owner'])==str(q['owner'])==a['ticket'].split('-')[0]
 neo='hot' in a
 h=a['hot']['ms'] if neo else a['measured_ms']
 assert len(h)in (0,3)and (not h or median(h)==a['warm_ms'])
 assert sha(next(f.glob('*.f32')))==a['output']
 assert a['w']==1280 and a['h']==720 and a['worst_pct']>=0 and a['negative']==0
 assert sha(Path(q['args'][0]))==q['sha']
 if neo:
  b=q['flags']
  assert b['NB_STILL_EXACT_GUIDES']==0 and b['NB_DENOISER']=='quality' and b['NB_OIDN_PREFILTER']=='accurate' and b['DENOISE']==1
  assert b['SEED']==a['seed'] and a['denoiser']=='oidn-quality-metal'
  assert o.count('oidn[metal]: execute ')==len(h)+1
  assert not re.search('exact (guide|aux) reuse=true|Metal retry|CPU fallback',o)
  if b.get('NB_UNIFORM_CAMERA'):
   assert b['NB_ADAPTIVE']==0 and b['NB_STILL_EMITTER_COVERAGE']==0
   profile=a.get('study')
   cap,goal={None:(48,.17),'strict48':(48,.03),'strict80':(80,.03)}[profile]
   assert (a['spp'],a['adaptive'])==(cap,0) and b['NB_INSTANCED_NOISE']==goal
   if profile: assert f.parts[0].startswith(('study','sensitivity'))
   assert len(a['uniform'])==len(h)+1
   assert a['uniform']==[json.loads(v[15:]) for v in o.splitlines() if v.startswith('CAMERA_RECEIPT ')]
   for frame in a['uniform']:
    assert (frame['cap'],frame['pilot'])==(cap,4) and abs(frame['target']-goal)<1e-6
    hist=frame['histogram']
    assert len(hist)==cap+1 and sum(hist)==1280*720 and all(isinstance(value,int)and value>=0 and (not value or i>0 and i%4==0) for i,value in enumerate(hist))
   assert abs(a['avg_spp']-sum(i*k for i,k in enumerate(hist))/(1280*720))<1e-8
  else:
   assert (a['spp'],a['adaptive'])==((80,.03)if a['scene']=='speaker_light'else(144,.017))
  version=Path(q['args'][0]).parent.name
 else:
  assert a['timer']=='render_call'and a['device']=='METAL'and a['denoise_gpu']
  assert a['sample_cap']==(32 if a['scene']=='speaker_light'else 256)
  version=a['version']
 libs=re.findall(r'nb: embedded still (\S+) bytes=(\d+) ok=(\w+) ms=([0-9.]+)',o)
 source=re.findall(r'hb: metal library +([0-9.]+) ms',o)
 entry=dict(ticket=a['ticket'],scene=a['scene'],run=f.name,arm=f.name[0]if neo else 'Cycles',version=version,seed=a['seed'],first=a['first_ms'],
  hot=median(h)if h else '',saved=([a['first_ms']]+h)[-1],times=' '.join(str(x)for x in [a['first_ms']]+h),
  first_trace=a.get('first_trace_ms',''),first_dn=a.get('first_denoise_ms',''),trace=a['trace_ms']if neo and h else '',dn=a['denoise_ms']if neo and h else '',
  avg_spp=a.get('avg_spp',''),embedded=' '.join('/'.join(e)for e in libs),source_ms=' '.join(source),noise=a['noise_pct'],bias=a['bias_pct'],worst=a['worst_pct'],
  ref=a['ref'],linear=a['output'],png=sha(next(f.glob('*.png'))),binary=q['sha'],request=sha(f/'request.json'),log=sha(f/'log'),
  flags=' '.join(str(k)+'='+str(v)for k,v in q['flags'].items()if k.startswith('NB_STILL_') or k in ('NB_UNIFORM_CAMERA','NB_INSTANCED_NOISE','NB_ADAPTIVE')))
 if neo and b.get('NB_UNIFORM_CAMERA'):
  entry['flags']+=' UNIFORM_CAP='+str(a['spp'])+' STUDY='+str(a.get('study')or'no')
 return entry
def audit(d,batch,code,out):
 base=d/batch/code
 rows=[];dirs=sorted((base).glob('*/stats.json'))
 if not dirs: dirs=sorted(base.glob('*/[er]*/'+code+'/*/stats.json'))
 assert len(dirs)>0
 for p in dirs:
  a=draw(p.parent);cy=draw(p.parent.parent/'cy-0')
  assert a['ticket']==cy['ticket']and a['ref']==cy['ref']==sha(d/(a['scene']+'.npy'))
  a.update(whole=all(abs(x['bias'])<=2 and x['worst']<=3 for x in (a,cy)) and a['noise']<=cy['noise'],
    cy_first=cy['first'],cy_hot=cy['hot'],cy_saved=cy['saved'],cy_noise=cy['noise'],cy_result=cy['linear'])
  if (p.parent/'history.json').exists():
   h=jsonfile(p.parent/'history.json')
   assert not a['hot']
   if h['cache']=='empty':assert not h['before']
   else:
    prev=p.parents[3]/'empty'/code/p.parent.name/'history.json'
    assert jsonfile(prev)['after']==h['before'],(p,'intervening cache change')
   a.update(order=h['order'],cache=h['cache'],files_before=len(h['before']),files_after=len(h['after']),
          bytes_before=sum(x[1] for x in h['before']),bytes_after=sum(x[1] for x in h['after']),inventory=sha(p.parent/'history.json'))
  rows.append(a)
 k,=set(z['ticket']for z in rows)
 print(batch,code,k,'lease',receipt(d,k),'sec')
 writecsv(out/(batch+'-'+code+'-wall.csv'),rows)
 if not rows[0]['hot']:
  for a in rows:print(*[a[x]for x in ['order','cache','arm','version','files_before','files_after']],round(a['first'],2),round(a['cy_first'],2),a['embedded'],a['source_ms'],a['whole'])
  return
 for arm in sorted(set(x['arm']for x in rows)):
  a=[v for v in rows if v['arm']==arm]
  m=lambda k:median(z[k]for z in a)if a[0][k]!=''else 0
  print(arm,len(a),*[round(m(k),2)for k in ['first','hot','saved','trace','dn']],round(m('cy_hot')/m('hot'),4),'wins',sum(z['saved']<z['cy_saved']for z in a),'whole',sum(z['whole']for z in a),'max',*[round(max(abs(z[k]) for z in a),5)for k in ['noise','bias','worst']])
  if arm=='Cycles':continue
  for b in sorted(set(x['arm']for x in rows if x['arm']<arm)):
   q=[v for v in rows if v['arm']==b]
   assert [v['seed']for v in a]==[v['seed']for v in q]
   print(' vs',b,*[round(median(100*(x[k]/y[k]-1)for x,y in zip(a,q)),2)for k in ['hot','trace','dn']],'identical',sum(x['linear']==y['linear']for x,y in zip(a,q)),sum(x['png']==y['png']for x,y in zip(a,q)))
if __name__=='__main__':
 root,out,*args=sys.argv[1:]
 for target in args:audit(Path(root),*target.split('/'),Path(out))
