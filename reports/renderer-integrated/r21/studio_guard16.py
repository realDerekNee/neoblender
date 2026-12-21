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
def consistent(before,after):
    if not before or not after:return False
    a,p=before
    b,q=after
    if any(p[1:]+q[1:]) or not 0<=p[0]<a[4] or not 0<=q[0]<b[4]:return False
    # Stable non-workqueue thread count, exact change in total attributed
    # to a sleeping OS pool. Original CPU/socket/page-in/event limits apply.
    return still_idle(a[:4]+(a[4]-p[0],)+a[5:],b[:4]+(b[4]-q[0],)+b[5:])
def idle(before,after):
    return consistent(before,after) and abs(before[1][0]-after[1][0])<=1

def confirm_pool(pid,before,current):
    # A whole sleeping workqueue group may be reclaimed or allocated at once.
    # Require an independent third snapshot for a multi-thread transition.
    if not consistent(before,current):return None
    if idle(before,current):return current
    time.sleep(.025)
    last=probe(pid)
    if not last or last[1]!=current[1]:return None
    if not idle(current,last) or not consistent(before,last):return None
    return last
class Monitor:
    def __init__(self):self.previous={}
    def screen(self,busy,running=False):
        other,checked=[],{}
        for pid,name in busy:
            if name!='Blender':
                other.append((pid,name));continue
            current=probe(pid)
            # A missing initial datum can never stand in for the first of two
            # idle samples. Only before launch, require a fresh PAIR on recovery.
            if pid not in self.previous and not running and current is None:
                time.sleep(.025)
                current=probe(pid)
                if not current:
                    other.append((pid,name));continue
                print('Studio restart idle window before launching',pid,file=sys.stderr,flush=True)
            if pid not in self.previous and not running and current:
                time.sleep(.65)
                self.previous[pid],current=current,probe(pid)
            # PIDWORKQUEUEINFO can be between two states. Confirm the full record a
            # second time, using the original pre-transition sample and all old limits.
            if current is None:
                time.sleep(.025)
                current=probe(pid)
                print('Studio probe second sample',pid,current,file=sys.stderr,flush=True)
            prev=self.previous.get(pid)
            verified=confirm_pool(pid,prev,current)
            if not verified:
                print('unverified Blender activity',pid,prev,current,file=sys.stderr,flush=True)
                other.append((pid,name));continue
            current=verified
            if prev[1]!=current[1]:
                print('idle OS pool transition',pid,prev,current,file=sys.stderr,flush=True)
            elif not running:
                print('verified idle Studio worker',pid,current,file=sys.stderr,flush=True)
            checked[pid]=current
        if running:
            other.extend((pid,'Studio worker changed') for pid in self.previous.keys()-checked.keys())
        self.previous=checked
        return other
