"""Archive only reviewable evidence and runners. Raw frames and source assets stay local."""
from pathlib import Path
import shutil,hashlib,json,re
d=Path('../../neoblender-renderer/integrated/r13')
dst=Path('reports/renderer-integrated/r13')
here=Path('.integrate')
def copy(p,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    raw=p.read_bytes()
    if target.suffix in ['.md','.py','.sh','.log','.csv','.txt','.json','.jsonl','.sha256']:
        raw=raw.replace(b'\r\n',b'\n')
        if target.suffix in ['.log','.txt'] and raw:
            raw=b'\n'.join(line.rstrip(b' \t') for line in raw.split(b'\n')).rstrip(b'\n')+b'\n'
        if b'\0' in raw:raise ValueError(str(p))
        # Preserve internal hashes, paths, offsets, and timing values. No credential fields in evidence.
        if re.search(br'(?i)(authorization: bearer [a-z0-9._-]+|github_pat_[A-Za-z0-9_]{20}|ghp_[A-Za-z0-9]{30}|sk-[A-Za-z0-9]{44})',raw):
            raise ValueError('unexpected credential in '+str(p))
    if target.is_file() and target.read_bytes()==raw:return
    target.write_bytes(raw)
for file in [*here.glob('*13.py'),*here.glob('*13.sh'),*here.glob('film13/*.py'),
             here/'check_only9.py',here/'worker12.py',here/'equal_noise.py',here/'test_equal_noise.py']:
    copy(file,d/'replay'/file.relative_to(here))
for file in [here/'equal_noise.py',here/'test_equal_noise.py']:
    target=Path('bench/integrated')/file.name
    if target.exists() and target.read_bytes()!=file.read_bytes():
        raise ValueError('existing file differs '+str(target))
    copy(file,target)
if not (d/'README.md').exists():
    (d/'README.md').write_text('''# 集成 R13

[报告](REPORT.md) · [十项汇总](summary.csv) · [手机](PHONE.md) · [方法](METHOD.md) · [原线对照](COMPARISON.md) · [冲突](CONFLICTS.md) · [测试](TESTS.md) · [交接](NEXT.md)

本目录为证据归档。原始大帧、场景文件、外部对照和本机程序留在 Mac mini 的 /Users/dereknee/Documents/flowith/neoblender-renderer/integrated/r13 及清单指向的历史参考目录。引用其它线的相对链接以这台机器的共享目录为准。replay 下的脚本在 .worktrees/nb-integrated-r4/.integrate 执行，依赖原始文件及校验清单。日志保留设备、锁号和实际路径。\n''')
ignore={'*.f32','*.linear','*.npy','*.exr','*.nb','*.blend','*.mp4','*.rgb','*.film','*.dylib'}
ignore_names={'render.path','cli.path','wasm.path','stop.txt','scene.json','ready'}
raw={}
records=[]
for p in sorted(d.rglob('*')):
    if not p.is_file() or p.is_symlink():continue
    key=p.relative_to(d)
    if any(p.match(pat) for pat in ignore) or p.suffix=='.png' and key.parts[0]!='perfume':
        records.append((str(key),p.stat().st_size))
        continue
    if p.name in ignore_names or p.suffix not in {'.log','.csv','.md','.json','.jsonl','.py','.sh','.sha256','.png','.txt','.patch'}:continue
    if p.stat().st_size>2*1024*1024:
        raw[str(key)]=hashlib.sha256(p.read_bytes()).hexdigest()
        continue
    if key.name=='archive-index.json':continue
    copy(p,dst/key)
index={'local_images':len(records),'local_bytes':sum(i[1] for i in records),'oversize_logs':raw,'runtime':(d/'revision.txt').read_text().strip()}
(d/'archive-index.json').write_text(json.dumps(index,indent=2)+'\n')
copy(d/'archive-index.json',dst/'archive-index.json')
print(len([p for p in dst.rglob('*') if p.is_file()]),'archived',index)
