"""Passive Studio contention log. No queue claim, rendering or process control."""
from collections import Counter
import datetime
import json
import os
import plistlib
import subprocess
import sys
import time


def sample():
    driver, = plistlib.loads(subprocess.check_output(['ioreg','-a','-r','-l','-c','AGXAccelerator']))
    times=Counter()
    for obj in driver.get('IORegistryEntryChildren',[]):
        name=obj.get('IOUserClientCreator','')
        for u in obj.get('AppUsage',[]):
            times[name]+=u.get('accumulatedGPUTime',0)
    return driver['PerformanceStatistics']['Device Utilization %'],times


def encoders():
    rows=subprocess.check_output(['ps','-ax','-o','pid=,ppid=,comm='],text=True).splitlines()
    ps={pid:(parent,os.path.basename(name)) for pid,parent,name in (r.split(None,2) for r in rows)}
    return [(pid,parent,ps.get(parent,('','unknown'))[1]) for pid,(parent,name) in ps.items()
            if name.lower()=='ffmpeg']


if __name__=='__main__':
    _,prev=sample()
    start=now=time.monotonic()
    while time.monotonic()-start<float(sys.argv[1]):
        time.sleep(3)
        util,current=sample()
        timestamp=time.monotonic()
        top=[(name,round(dt/1e6,2)) for name,dt in (current-prev).most_common(6) if name in prev and dt>1e7]
        print(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                              utilization=util,interval_s=timestamp-now,active_ms=top,ffmpeg=encoders())),flush=True)
        now,prev=timestamp,current
