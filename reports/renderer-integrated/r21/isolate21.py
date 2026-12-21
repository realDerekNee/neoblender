"""Only the current lease owns its temporary files. Always archive small evidence and discard buffers."""
import csv, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

report = Path(__file__).resolve().parent
work = Path('.integrate/rr21').resolve()
base = work/'tmp'
label,task = sys.argv[1:3]
assert __debug__ and all(re.fullmatch('[A-Za-z][A-Za-z0-9_]*',z) for z in [task,label])
assert base.resolve()==base and report.name=='r21' and (report/(task+'.py')).is_file()
assert os.environ['INTEGRATED_LOCK_OWNER']==Path('../../.gpu-bench.lock').read_text().strip()
assert shutil.disk_usage(base).free>6*2**30
target = report/'evidence'/label
target.mkdir(exist_ok=False)
with tempfile.TemporaryDirectory(dir=base,prefix=label+'-') as temp:
    top=Path(temp)
    env=dict(os.environ,I21_JOBDIR=temp,I21_LABEL=label,TMPDIR=temp,NB_STILL_EXACT_GUIDES='0',HB_STILL_EXACT_GUIDES='0')
    rc=1
    try:
        from idle21 import inspect
        if inspect(top):
            rc=subprocess.run([sys.executable,'-B',report/(task+'.py'),*sys.argv[1:]],env=env).returncode
        else:rc=75
    finally:
        files=[]
        for p in sorted(top.rglob('*')):
            if p.is_symlink() or not p.is_file() or top not in p.resolve().parents:continue
            rel=p.relative_to(top)
            if p.suffix.lower() not in {'.json','.log','.txt','.png','.csv','.jsonl','.md'}:continue
            if p.stat().st_size>24*2**20:continue
            path=target/rel
            path.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(p,path)
            files.append([str(rel),p.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest()])
        (target/'manifest.json').write_text(json.dumps(dict(label=label,task=task,owner=env['INTEGRATED_LOCK_OWNER'],rc=rc,files=files),indent=2)+'\n')
assert not top.exists()
print('lease scratch released',label,rc,len(files),flush=True)
raise SystemExit(rc)
