"""Select validation-only if an independently verified CPU draw is already running."""
from nonscore12 import api,tests_only
import os,time
assert api.LOCK.read_text().strip()==os.environ['INTEGRATED_LOCK_OWNER']
for i in range(4):
    status=api.quiet.competing()
    if status!=tests_only(status):
        print(time.ctime(),'verified CPU reference overlaps preflight; no timed pair until fully exclusive',flush=True)
        raise SystemExit(71)
    if i!=3:time.sleep(.42)
