"""One queued R9 batch. Use only frozen R8 or isolated R9 builds and named camera films."""
import os
import sys
import time
import glass
import glass_six
from glass_seven import guarded_entry
import run

ROOT = run.out/"glass/r9"
NAMES = {"whisky","water","ring","perfume_glass"}


def main(specs):
    print("worker",os.getpid(),time.strftime("%FT%T"),flush=True)
    glass.base = ROOT/"product6"
    run.guarded = guarded_entry(run.guarded)
    with run.serial_worker() as worker, glass_six.idle_filter():
        for spec in specs:
            print("begin",spec,time.strftime("%FT%T"),flush=True)
            if spec.startswith("controls:"):
                from nine_defaults import batch
                _,build,n=spec.split(":")
                batch(build,int(n),held=True)
                continue
            name,method,build,cap,threshold,seed=spec.split(":")
            assert name in NAMES and (build=="r8scene" or build.startswith("r9"))
            assert method.startswith(("studio.","cascade."))
            assert 1 <= int(cap) <= 1920 and 0 < int(threshold) <= 30
            try:
                glass.neo(name,1920,method,build,cap,threshold,seed,"1")
            except RuntimeError as exc:
                worker.release()
                print("dropped",str(exc),flush=True)
                raise
    print("done",time.strftime("%FT%T"),flush=True)


if __name__=="__main__":
    main(sys.argv[1:])
