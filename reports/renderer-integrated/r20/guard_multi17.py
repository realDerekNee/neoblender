"""Monitor all non-owned load and include only verified Blender child renderer memory."""
from pathlib import Path
import atexit,ctypes as ct,os,sys,subprocess as sp,shutil

def retired(pid,authenticated,snapshot,parent=None):
    # A live PID without a verified parent/command is never whitelisted.
    if pid not in authenticated:return False
    if pid in snapshot:
        if parent is None:return False
        status=sp.run(['ps','-p',str(int(pid)),'-o','ppid=,state='],text=True,capture_output=True)
        fields=status.stdout.split()
        if status.returncode==0:
            if len(fields)!=2 or fields[0]!=str(parent) or not fields[1].startswith('Z'):return False
            print('REAPING_AUTHENTICATED_CHILD',pid,parent,file=sys.stderr,flush=True)
            return True
        # An authenticated PID may have exited between these snapshots.
        # Still require kernel confirmation below. Never ignore a live PID.
    try:
        os.kill(int(pid),0)
    except ProcessLookupError:
        return True
    except (OSError,ValueError):
        return False
    return False

def install(api):
    api.quiet.ALLOWED.update({'instanced','physics_probe','volume_frames','volume_ir','production'})
    previous=api.competitors
    expected=os.getenv('R17_OWN_INSTANCED')
    footprint=os.getenv('INTEGRATED_FOOTPRINT')=='1'
    peaks=[0,0,0]
    lib=ct.CDLL(None)
    def sample(pid):
        x=(ct.c_uint64*64)()
        return 0 if lib.proc_pid_rusage(int(pid),4,x) else max(x[9],x[30])
    from layer_guard17 import register,account
    layers=None
    seen={}
    def watch(job,counters):
        nonlocal layers
        if expected and layers is None and os.getenv('R17_LAYER_LIMITS'):
            layers=register(job.args,expected)
        per_frame=set()
        busy=previous(job,counters)
        if not footprint:return busy
        data=sp.check_output(['ps','-ax','-o','pid=,ppid=,rss=,comm='],text=True)
        own=set()
        snapshot=set()
        sizes=[sample(job.pid),0,0]
        for s in data.splitlines():
            pid,parent,rss,command=s.split(None,3)
            snapshot.add(pid)
            name=Path(command).name
            if name=='MTLCompilerService':
                sizes[2]+=max(int(rss)*1024,sample(pid))
            elif expected and name=='instanced' and parent==str(job.pid) and Path(command).resolve()==Path(expected).resolve() and Path(job.args[0]).name=='Blender':
                if layers is not None:account(layers,pid,seen,per_frame)
                sizes[1]+=max(int(rss)*1024,sample(pid))
                own.add(pid)
        if len(own)>(len(set(layers.values())) if layers else 1):raise RuntimeError('multiple instance jobs')
        used=sizes[0]+sizes[1]
        peaks[:]=[max(used,peaks[0]),max(sum(sizes),peaks[1]),max(sizes[1],peaks[2])]
        if peaks[0]>26*2**30 or peaks[1]>27*2**30 or shutil.disk_usage(Path.cwd()).free<650*2**20:
            raise RuntimeError('DISCARD device memory plus RAM staging, or free storage')
        # A renderer that has already passed exact parent, executable and layer
        # validation can exit between the two ps snapshots. Never waive a live
        # or unknown process. Bound the reaping window and fail closed.
        remaining=[]
        for pid,n in busy:
            if n=='instanced' and pid in own:continue
            if n=='instanced' and retired(pid,seen.values(),snapshot,job.pid):
                print('RETIRED_LAYER',pid,file=sys.stderr,flush=True)
                continue
            if n=='instanced' and pid in seen.values() and pid not in own:
                import time
                for _ in range(3):
                    time.sleep(.015)
                    try:os.kill(int(pid),0)
                    except ProcessLookupError:
                        print('REAPED_R20',pid,job.pid,file=sys.stderr,flush=True)
                        break
                    except OSError:
                        remaining.append((pid,n))
                        break
                    info=sp.run(['ps','-p',str(int(pid)),'-o','ppid=,state='],text=True,capture_output=True)
                    if not info.returncode:
                        a=info.stdout.split()
                        if len(a)!=2 or a[0]!=str(job.pid) or not a[1].startswith('Z'):
                            remaining.append((pid,n))
                            break
                else:
                    remaining.append((pid,n))
                continue
            remaining.append((pid,n))
        return remaining
    if footprint:atexit.register(lambda:print('MEMORY_BYTES',*peaks,file=sys.stderr))
    api.competitors=watch
