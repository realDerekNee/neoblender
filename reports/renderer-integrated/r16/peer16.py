"""Log external encoder ancestry without recording arbitrary arguments. Never change the rejection."""
import sys,subprocess as sp,re
def observe(fn):
    seen=set()
    def run(job,counters):
        busy=fn(job,counters)
        for pid,name in busy:
            if name!='ffmpeg' or pid in seen:continue
            seen.add(pid)
            try:
                info=[]
                for depth in range(4):
                    details=sp.run(['ps','-p',str(int(pid)),'-o','ppid=,comm='],text=True,capture_output=True)
                    if details.returncode:break
                    parent,exe=details.stdout.strip().split(None,1)
                    command=sp.check_output(['ps','-p',pid,'-o','command='],text=True)
                    paths=re.findall(r'/(?:flowith|\.worktrees)/([A-Za-z0-9._-]+)',command)
                    info.append((pid,exe.rsplit('/',1)[-1],parent,sorted(set(paths))))
                    if int(parent)<2:break
                    pid=parent
                print('REJECT encoder ancestry',info,file=sys.stderr,flush=True)
            except Exception:print('REJECT transient encoder',file=sys.stderr,flush=True)
        return busy
    return run
