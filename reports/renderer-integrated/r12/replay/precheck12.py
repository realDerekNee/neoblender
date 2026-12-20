"""Observe the tail of encoders from preceding tickets before sampling."""
import sys, os, time
sys.path.insert(0,'bench/core')
import quiet
sys.path.insert(0,"bench/integrated")
from studio_idle import Monitor
from check_only12 import tests_only
workers = Monitor()
deadline=time.monotonic()+min(112,float(os.environ["INTEGRATED_STOP_AT"])-time.time()-20)
clean_since=None
while True:
    if quiet.LOCK.read_text().strip()!=os.environ['INTEGRATED_LOCK_OWNER']:
        raise SystemExit(76)
    procs=workers.screen(tests_only(quiet.competing()))
    if not procs:
        if clean_since is None: clean_since=time.monotonic()
        if time.monotonic()-clean_since >= 9: break
        if time.monotonic() >= deadline: raise SystemExit(75)
        time.sleep(1)
        continue
    clean_since=None
    print(time.ctime(), "outside active measurement", procs, flush=True)
    if time.monotonic() >= deadline:
        raise SystemExit(75)
    time.sleep(1)
