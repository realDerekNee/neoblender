"""Distinguish Darwin's idle workqueue threads from the service's own workers."""
import ctypes as ct,sys,time
from studio_idle import sample,still_idle
def pool(pid):
    # Darwin sys/proc_info.h: PROC_PIDWORKQUEUEINFO and proc_workqueueinfo.
    words=(ct.c_uint32*4)()
    read=ct.CDLL('/usr/lib/libproc.dylib').proc_pidinfo
    return tuple(words) if read(int(pid),12,0,words,ct.sizeof(words))==ct.sizeof(words) else None
def probe(pid):
    first=pool(pid)
    data=sample(pid)
    last=pool(pid)
    if not data or not first or first!=last or any(last[1:]) or last[0]>data[4]:return None
    return data,last
def idle(before,after):
    if not before or not after:return False
    a,p=before
    b,q=after
    if any(p[1:]+q[1:]) or abs(p[0]-q[0])>1:return False
    # Stable non-workqueue thread count, exact change in total attributed
    # to a sleeping OS pool. Original CPU/socket/page-in/event limits apply.
    return still_idle(a[:4]+(a[4]-p[0],)+a[5:],b[:4]+(b[4]-q[0],)+b[5:])
class Monitor:
    def __init__(self):self.previous={}
    def screen(self,busy,running=False):
        other,checked=[],{}
        for pid,name in busy:
            if name!='Blender':
                other.append((pid,name));continue
            current=probe(pid)
            if pid not in self.previous and not running and current:
                time.sleep(.65)
                self.previous[pid],current=current,probe(pid)
            prev=self.previous.get(pid)
            if not idle(prev,current):
                print('unverified Blender activity',pid,prev,current,file=sys.stderr,flush=True)
                other.append((pid,name));continue
            if prev[1]!=current[1]:
                print('idle OS pool transition',pid,prev,current,file=sys.stderr,flush=True)
            elif not running:
                print('verified idle Studio worker',pid,current,file=sys.stderr,flush=True)
            checked[pid]=current
        if running:
            other.extend((pid,'Studio worker changed') for pid in self.previous.keys()-checked.keys())
        self.previous=checked
        return other
