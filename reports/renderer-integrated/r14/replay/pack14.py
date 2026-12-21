"""Archive only reviewable evidence and runners. Raw frames and source assets stay local."""
from pathlib import Path
import shutil,hashlib,json,re
d=Path('../../neoblender-renderer/integrated/r14')
dst=Path('reports/renderer-integrated/r14')
here=Path('.integrate')
def copy(p,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    raw=p.read_bytes()
    if target.suffix in ['.md','.py','.sh','.log','.csv','.txt','.json','.jsonl','.sha256']:
        raw=raw.replace(b'\r\n',b'\n')
        # Preserve the local signed pilot input. Only the public excerpt drops its terminal blank line.
        if target.as_posix().endswith('/candidates/bistro/classroom14.py') and raw.endswith(b'\n\n'):
            raw=raw[:-1]
        if target.suffix in ['.log','.txt'] and raw:
            raw=b'\n'.join(line.rstrip(b' \t') for line in raw.split(b'\n')).rstrip(b'\n')+b'\n'
        if b'\0' in raw:raise ValueError(str(p))
        # Preserve internal hashes, paths, offsets, and timing values. No credential fields in evidence.
        if re.search(br'(?i)(authorization: bearer [a-z0-9._-]+|github_pat_[A-Za-z0-9_]{20}|ghp_[A-Za-z0-9]{30}|sk-[A-Za-z0-9]{44})',raw):
            raise ValueError('unexpected credential in '+str(p))
    if target.is_file() and target.read_bytes()==raw:return
    target.write_bytes(raw)
here=Path('.integrate')
runner=here/'rc14'
if not (d/'freeze.txt').exists() and (d/'final').exists():raise RuntimeError('pre-freeze final output')
if (d/'final').exists() and (d/'revision.txt').read_text()!=(d/'freeze.txt').read_text():raise RuntimeError('changed revision')
for file in [*runner.glob('*.py'),*runner.glob('*.sh'),*runner.glob('film13/*.py'),
             here/'check_only9.py',here/'check_only13.py',here/'worker12.py',here/'tests14.py',here/'pack14.py',here/'pilot_proof14.py',here/'candidate14.py',here/'safeguard14.py']:
    if file.is_file() and file.name not in ('configure14.py','cache_clones.py'):
        copy(file,d/'replay'/file.relative_to(here))
ignore={'*.f32','*.linear','*.npy','*.exr','*.nb','*.blend','*.mp4','*.rgb','*.film','*.dylib'}
ignore_names={'render.path','cli.path','wasm.path','stop.txt','scene.json','ready'}
raw={}
records=[]
for p in sorted(d.rglob('*')):
    if not p.is_file() or p.is_symlink():continue
    key=p.relative_to(d)
    if any(p.match(pat) for pat in ignore) or p.suffix=='.png' and key.parts[:2]!=('final','review'):
        records.append((str(key),p.stat().st_size))
        continue
    if p.name in ignore_names or p.suffix not in {'.log','.csv','.md','.json','.jsonl','.py','.sh','.sha256','.png','.txt','.ok','.patch'}:continue
    if p.stat().st_size>2*1024*1024:
        raw[str(key)]=hashlib.sha256(p.read_bytes()).hexdigest()
        continue
    if key.name=='archive-index.json':continue
    copy(p,dst/key)
index={'local_images':len(records),'local_bytes':sum(i[1] for i in records),'oversize_logs':raw,'runtime':(d/'revision.txt').read_text().strip()}
(d/'archive-index.json').write_text(json.dumps(index,indent=2)+'\n')
copy(d/'archive-index.json',dst/'archive-index.json')
print(len([p for p in dst.rglob('*') if p.is_file()]),'archived',index)
