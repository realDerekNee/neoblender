"""Optional local benchmark quality control on a shared macOS workstation.

Only CPU totals and worker counts are retained. The optional steady-background
control is a distinct cohort, never pooled with quiet runs. It admits one
standalone Blender workload at a stable four cores, with other NeoBlender
sessions idle. Normal quiet runs still count Blender as a renderer. One fully
occupied CPU is 100. Never inspect command arguments. Call observe() just
outside, never inside, a measured request. Enable with NB_OBSERVE_CPU=1.
"""
import os, time, subprocess
from pathlib import Path

def observe():
    if os.getenv('NB_OBSERVE_CPU')!='1': return {}
    t=time.monotonic()
    rows=subprocess.check_output(['ps','-axo','pid,ppid,pcpu,comm'],text=True).splitlines()[1:]
    build,render,background=0.,0.,0.
    active=0
    steady=os.getenv('NB_STEADY_CONTROL')=='1'
    for line in rows:
        fields=line.strip().split(None,3)
        if len(fields)!=4:continue
        pid,ppid,u,exe=fields
        if int(pid)==os.getpid() or int(ppid)==os.getpid(): continue
        command=Path(exe).name.lower()
        if steady and command=='blender':
            background+=float(u)
            active+=int(float(u)>5)
        elif command.startswith(('neoblender','blender','web_cpu','walk1')):
            render+=float(u)
        elif command.startswith(('mtlcompilerservice','swift','rustc','cargo','xcodebuild','clang','node','python','ffmpeg','wasm-opt')):
            build+=float(u)
    record=dict(time=round(t,2),render=round(render,1),other=round(build,1))
    if steady:record.update(blender=round(background,1),blender_workers=active)
    return record

def admitted(q):
    if q['render']>=45 or q['other']>=140:return False
    if 'blender' not in q:return True
    return q['render']<1 and q['blender_workers']==1 and 370<=q['blender']<=410

last_approved=None
def admission(log):
    if os.getenv('NB_OBSERVE_CPU')!='1':return
    # Pause between pairs if another renderer starts or the host is under
    # sustained build load. No stopping, reprioritizing or modifying peers.
    global last_approved
    start=time.monotonic()
    stable=0
    while True:
        reading=observe()
        if admitted(reading):
            stable+=1
            if (last_approved is not None and stable==1) or stable>=3:
                log.append(reading)
                last_approved=reading
                return
        else:
            last_approved=None
            stable=0
        if time.monotonic()-start>float(os.getenv("NB_QUIET_WAIT","150")):
            raise RuntimeError('Workstation in use. Resume this experiment in a quieter window.')
        time.sleep(0.9)

def busy(readings):
    global last_approved
    if os.getenv('NB_CHECK_OVERLAP')!='1':return False
    if any(not admitted(q) for q in readings):
        last_approved=None
        return True
    return False
