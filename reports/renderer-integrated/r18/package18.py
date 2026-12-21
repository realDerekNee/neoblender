"""Copy small, complete reproduction evidence. No frames or live scratch buffers in git."""
from pathlib import Path
import sys,shutil,hashlib
r=Path(__file__).resolve().parent
out=Path(sys.argv[1])
assert out.as_posix()=='reports/renderer-integrated/r18'
if out.resolve()!=r:
    for f in r.rglob('*'):
        if f.is_symlink() or not f.is_file():continue
        path=f.relative_to(r)
        if f.name.startswith('job-') or f.suffix not in ('.md','.py','.csv','.patch','.json','.sh','.txt','.log','.jsonl'):continue
        if path.parts[0]=='evidence':
            if not (r/'evidence'/path.parts[1]/'manifest.json').exists():continue
            if f.name in ('inputs.json','data.jsonl','settings.json','native.json','programs.json'):continue
            if f.suffix in ('.txt','.jsonl','.log') and f.name!='manifest.json':continue
        if f.stat().st_size>900000:continue
        dst=out/path
        assert out.resolve() in dst.resolve().parents
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dst)
        assert dst.read_bytes()==f.read_bytes()
print('small proof set',sum(f.stat().st_size for f in out.rglob('*') if f.is_file()))
