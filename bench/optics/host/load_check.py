"""Optional local benchmark quality control on a shared macOS workstation.

Only the sum of CPU usage in each workload class is retained. One fully
occupied CPU is 100. Never inspect command arguments. Call observe() just
outside, never inside, a measured request. Enable with NB_OBSERVE_CPU=1.
"""
import os, time, subprocess
from pathlib import Path

def observe():
    if os.getenv('NB_OBSERVE_CPU')!='1': return {}
    t=time.monotonic()
    rows=subprocess.check_output(['ps','-axo','pid,ppid,pcpu,comm'],text=True).splitlines()[1:]
    build,render=0.,0.
    for line in rows:
        fields=line.strip().split(None,3)
        if len(fields)!=4:continue
        pid,ppid,u,exe=fields
        if int(pid)==os.getpid() or int(ppid)==os.getpid(): continue
        command=Path(exe).name.lower()
        if command.startswith(('neoblender','blender','web_cpu','walk1')):
            render+=float(u)
        elif command.startswith(('mtlcompilerservice','swift','rustc','cargo','xcodebuild','clang','node','python','ffmpeg','wasm-opt')):
            build+=float(u)
    return dict(time=round(t,2),render=round(render,1),other=round(build,1))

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
        if reading['render']<45 and reading['other']<140:
            stable+=1
            if (last_approved is not None and stable==1) or stable>=3:
                log.append(reading)
                last_approved=reading
                return
        else:
            last_approved=None
            stable=0
        if time.monotonic()-start>150:
            raise RuntimeError('Workstation in use. Resume this experiment in a quieter window.')
        time.sleep(0.9)

def busy(readings):
    global last_approved
    if os.getenv('NB_CHECK_OVERLAP')!='1':return False
    if any(q['render']>=45 or q['other']>=140 for q in readings):
        last_approved=None
        return True
    return False
