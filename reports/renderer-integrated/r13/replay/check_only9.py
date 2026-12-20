"""Non-timed tests only. Preserve the GPU gate and log any separate CPU batches."""
from pathlib import Path
import subprocess, sys

def tests_only(rows):
    if not rows: return []
    known=Path(__file__).resolve().parents[2]/'nb-render-core/target/single/build/release/examples'
    others=[]
    for pid, exe in rows:
        if exe in ('cpu_low','cpu_filters','cpu_schedule','cpu_film','raw_neo'):
            text=subprocess.run(['ps','-p',pid,'-o','comm='],capture_output=True,text=True)
            if text.returncode==0 and text.stdout.strip()==str(known/exe):
                print('unscored validation only, separate CPU task',pid,exe,flush=True,file=sys.stderr)
                continue
        others.append((pid,exe))
    return others
