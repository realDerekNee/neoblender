"""Keep the unfiltered failure count separate from individual diagnostic runs."""
from pathlib import Path
import csv,re,json
d=Path('../../neoblender-renderer/integrated/r14')
raw=(d/'workspace.log').read_text()
counts={k:sum(map(int,re.findall(r'test result: [^\n]*? (\d+) '+k,raw))) for k in ('passed','failed','ignored')}
failures=sorted(set(re.findall(r'^test (\S+) \.\.\. FAILED',raw,re.M)))
skips=sorted(re.findall(r'^test (\S+) \.\.\. ignored',raw,re.M))
assert len(skips)==counts['ignored'] and len(set(skips))==len(skips)
explicit={}
for f in sorted(d.glob("*.log")):
 if f.stem in ('workspace','window-fusion'):continue
 text=f.read_text(errors='replace')
 if 'test result: ok.' not in text or 'test result: FAILED.' in text or 'TEST_TIMEOUT' in text:continue
 if any(k in text.lower() for k in ('gpu hang','metal command buffer error','kiogpu','mtlcommandbuffererror','gpu timeout','retrying on metal')):continue
 for name in re.findall(r'^test (\S+) \.\.\. ',text,re.M):
  explicit.setdefault(name,[]).append(f.name)
with (d/'supplements.csv').open('w') as stream:
 w=csv.writer(stream,lineterminator='\n')
 w.writerow(['test','successful_supplement'])
 w.writerows((name,' '.join(explicit.get(name,[]))) for name in skips)
counts['missing']=sorted(set(skips)-explicit.keys())
counts['failures']=failures
counts['physical']={}
for hw in ['metal','cpu']:
 for lane in ['physics','product']:
  for label,n in [('common',45),('needle',6)]:
   name=f'{hw}-{lane}-{label}'
   path=d/f'post-r10/{name}.csv'
   data=list(csv.DictReader(path.open())) if path.exists() else []
   counts['physical'][name]=[sum(r['passed']=='True' for r in data),len(set(r['check'] for r in data)),n]
p=(d/'python-final.log').read_text() if (d/'python-final.log').exists() else ''
counts.update(python=sum(map(int,re.findall(r'Ran (\d+) tests?',p))),python_suites=len(re.findall(r'^OK$',p,re.M)))
counts['other']={k:(d/f'{k}.ok').is_file() for k in ['metal-correctness','switch-0','switch-1','switch-2','core-animation','python-final','cli-roundtrip','vol-probe','volume-window','fog-strict','terminal-strict-0','terminal-strict-1','wasm-timing','bvh-timing','clear-0','clear-1','test_camera_clip','test_editable_booleans']}
counts['window']=[s for s in raw.splitlines() if 'window diverges' in s]
(d/'checks.json').write_text(json.dumps(counts,indent=2)+'\n')
print(str({k:v for k,v in counts.items() if k not in ('physical','other','missing')}))
print('missing',len(counts['missing']),counts['missing'][:3],'other gaps',[k for k,v in counts['other'].items() if not v])
