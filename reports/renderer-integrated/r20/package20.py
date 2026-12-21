"""Copy small, complete reproduction evidence. No frames or live scratch buffers in git."""
from pathlib import Path
import sys,shutil,hashlib
r=Path(__file__).resolve().parent
out=Path(sys.argv[1])
assert out.as_posix()=='reports/renderer-integrated/r20'
if out.resolve()!=r:
    for f in r.rglob('*'):
        if f.is_symlink() or not f.is_file():continue
        path=f.relative_to(r)
        plot=len(path.parts)==1 and f.name.startswith(('uniform-','detail-','unpaired-')) and f.suffix=='.png'
        if not plot and (f.name.startswith('job-') or f.suffix not in ('.md','.py','.rs','.csv','.patch','.json','.sh','.txt','.log','.jsonl')):continue
        if path.parts[0]=='evidence':
            if not (r/'evidence'/path.parts[1]/'manifest.json').exists():continue
            if f.name in ('inputs.json','data.jsonl','settings.json','native.json','programs.json'):continue
            if f.suffix in ('.txt','.jsonl','.log') and path.as_posix() not in ('evidence/scanNeo/post1/run.log','evidence/scanRefTiles/ref/run.log','evidence/raceC/ref/run.log','evidence/raceC/post1/run.log','evidence/springNeo/post1/run.log','evidence/springNeo/post2/run.log','evidence/allC/qa/workspace.log','evidence/testVis/qa/workspace.log','evidence/testFresh/qa/guide-proof.log'):continue
        if f.stat().st_size>(18000000 if plot else 900000):continue
        dst=out/path
        assert out.resolve() in dst.resolve().parents
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,dst)
        assert dst.read_bytes()==f.read_bytes()
        if path.as_posix()=='ENTRY.md':
            # Full-resolution photographs stay in the local evidence directory.
            import re
            plain=re.sub(r'\[([^]]+)\]\((evidence/[^)]*\.png)\)',r'\1 `\2`',dst.read_text())
            dst.write_text(plain.rstrip()+'\n\n全分辨率图片保留在 Mac mini 的 `neoblender-renderer/integrated/r20/` 下，路径相对于该目录。\n')
print('small proof set',sum(f.stat().st_size for f in out.rglob('*') if f.is_file()))
