"""Untimed CPU-only physics run. No renderer, GPU or FIFO subprocess except the CPU probe."""
import csv,sys,tempfile
from pathlib import Path
r=Path(__file__).resolve().parent
script=r/'physical21.py'
import subprocess as sp,os,shutil
work=Path('.integrate/rr21').resolve()
assert shutil.disk_usage(work).free>8*2**30
probe=(work/'probe-build/src/crates/neoblender-render/src/bin/physics_probe.rs').read_text()
assert 'let gpu = args[3] == "metal";' in probe and 'else { RenderDevice::Cpu }' in probe
assert 'assert_eq!(stats.device, args[3]);' in probe
target=r/'physics-cpu'
assert not target.exists()
with tempfile.TemporaryDirectory(dir=work/'tmp') as d:
    base=Path(d)
    sys.argv=[str(script),'cpuOffline','physics','cpu','candidate','hard7d92a8']
    code=script.read_text().replace("assert device in ('cpu','metal')\nout=start(label)","assert device=='cpu'\nout=base")
    assert 'start(label)' not in code
    def deny(event,args):
        if event=='subprocess.Popen':
            cmd=args[1]
            assert Path(cmd[0]).name=='physics_probe' and len(cmd)==4 and cmd[-1]=='cpu'
            assert Path(cmd[0]).resolve().is_relative_to(work/'probe-build/ready')
        if event in ('os.system','os.exec','os.posix_spawn'):raise RuntimeError(event)
    namespace={'__file__':str(script),'__name__':'__main__','base':base}
    sys.addaudithook(deny)
    exec(compile(code,str(script),'exec'),namespace)
    target.mkdir()
    with (target/'proof.csv').open('w') as file:
        writer=csv.writer(file,lineterminator='\n')
        writer.writerow(['path','bytes','sha256'])
        for f in sorted(base.rglob('*')):
            if not f.is_file():continue
            rel=f.relative_to(base)
            writer.writerow([rel,f.stat().st_size,namespace['l'].digest(f)])
            if f.suffix in {'.csv','.jsonl','.json','.log'}:
                (target/rel).parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(f,target/rel)
