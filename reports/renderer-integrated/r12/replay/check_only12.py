"""Classify an external CPU reference solely for non-scoring correctness jobs.
No official timing driver imports this module. Programs, paths and parent must
all match. Any unknown Blender process is still a veto.
"""
from pathlib import Path
import subprocess as sp, hashlib, time, os, json, sys, re
from check_only9 import tests_only as simple
work=Path(__file__).resolve().parents[3]
assert work.name=='flowith'
root=work/'.worktrees/nb-caustics'
folder=work/'neoblender-renderer/caustics/glass/r7/product6/1920/whisky/cycles'
o=work/'neoblender-renderer/integrated/r12'
seen=set()
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def cli(pid):
    a=sp.run(['ps','-p',pid,'-o','ppid=,args='],text=True,capture_output=True)
    return a.stdout.split() if a.returncode==0 else []
def whisky(pid):
    if not pid.isdecimal():return False
    child=cli(pid)
    if len(child)<3 or child[1]!='/Applications/Blender.app/Contents/MacOS/Blender':return False
    m=re.fullmatch(r'filmcaskcpu(\d{3})',child[-2])
    if not m or not 1<=int(m[1])<96:return False
    seed=8100037+1009*int(m[1])
    script=root/'bench/caustics/glass_cycles.py'
    parent=cli(child[0])
    if len(parent)!=5 or parent[2:4]!=['-u','bench/caustics/whisky_cpu.py'] or parent[4] not in ('whisky48','whisky64','whisky80'):return False
    if child[2:-2]!=['-b','--factory-startup','--disable-autoexec',str(root/'target/caustics/whisky.blend'),'-t','4','--python-exit-code','1','--python',str(script),'--','whisky',str(folder),'1920']:return False
    if not re.fullmatch(f'128_{seed}_0x(384|768|192|256|512)',child[-1]):return False
    if sha(script)!='d28a1f5de08c7da559c214d737ca6c32b1bf142342b6cdc03bfda1ecebe89950' or sha(script.parent/'whisky_cpu.py')!='235801d983cc085d5cc5b22010e02c7b97ed7e6388641492a33be2bae61c234c':return False
    if (pid,child[-2]) not in seen:
        seen.add((pid,child[-2]))
        print('quality only, CPU peer',pid,child[-2],flush=True,file=sys.stderr)
        if os.environ.get('INTEGRATED_LOCK_OWNER'):
            with (o/'monitor/quality-peers.jsonl').open('a') as f:
                print(json.dumps(dict(date=time.ctime(),owner=os.environ['INTEGRATED_LOCK_OWNER'],pid=pid,parent=child[0],stage=child[-2],seed=seed,checker=Path(sys.argv[0]).name,sha=sha(script))),file=f)
    return True
def tests_only(rows):
    return [(p,n) for p,n in simple(rows) if not (n=="Blender" and (whisky(p) or diagnostic_room(p)) or n=="tilt" and cpu_tilt(p))]

def diagnostic_room(pid):
    if not pid.isdecimal():return False
    child=cli(pid)
    s=work/'.worktrees/nb-render-core/bench/core/trace_room_truth.py'
    plan=work/'neoblender-renderer/core/round149/cpu/plan.json'
    if child[1:]!=['/Applications/Blender.app/Contents/MacOS/Blender','-b','--factory-startup','--disable-autoexec','-t','2','--python-exit-code','2','--python',str(s),'--',str(plan)]:return False
    if cli(child[0])[2:]!=['bench/core/trace_room_truth.py','../../neoblender-renderer/core']:return False
    if sha(s)!='aa241a054cf6e0c727c9c8a50dbd9879a42ff4af11210a670ec4e4378f2228d1':return False
    if (pid,'core149') not in seen:
        seen.add((pid,'core149'))
        print('quality only, CPU peer',pid,'trace_room_truth',flush=True,file=sys.stderr)
        if os.environ.get('INTEGRATED_LOCK_OWNER'):
            with (o/'monitor/quality-peers.jsonl').open('a') as f:
                print(json.dumps(dict(date=time.ctime(),owner=os.environ['INTEGRATED_LOCK_OWNER'],pid=pid,parent=child[0],stage='core149',checker=Path(sys.argv[0]).name,sha=sha(s))),file=f)
    return True

def cpu_tilt(pid):
    if not pid.isdecimal():return False
    child=cli(pid)
    exe=work/'.worktrees/nb-render-core/target/single/glass-tilt-r8/tilt'
    if len(child)!=9 or child[1:3]!=[str(exe),'still'] or child[4:6]!=['256','144'] or child[7]!='1':return False
    if sha(exe)!='165e713ffcdd3621298870cbe3c4b52e00adbe1d855ff8904c728a7d4fbc5c1c':return False
    if pid not in seen:
        seen.add(pid)
        print('quality only, CPU tilt',pid,flush=True,file=sys.stderr)
        if os.environ.get('INTEGRATED_LOCK_OWNER'):
            with (o/'monitor/quality-peers.jsonl').open('a') as f:
                print(json.dumps(dict(date=time.ctime(),owner=os.environ['INTEGRATED_LOCK_OWNER'],pid=pid,parent=child[0],stage='tilt',checker=Path(sys.argv[0]).name,sha=sha(exe))),file=f)
    return True
