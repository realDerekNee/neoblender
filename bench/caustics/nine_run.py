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
        # A single-round manifest can be resumed on a later ticket. No
        # background fan-out, even when a holdout stage expands to 12 films.
        pending=list(specs)
        if pending[:1]==["once"]:
            pending.pop(0)
            worker.single_round=True
            worker.contention_grace=3
        while pending:
            spec=pending.pop(0)
            if spec.startswith("confirm:"):
                from nine_confirm import confirm
                _,build,rank=spec.split(":")
                if worker.started is not None and time.monotonic()-worker.started>245:
                    worker.release()
                    if worker.single_round:
                        return
                pending[:0]=confirm(build,int(rank))
                continue
            print("begin",spec,time.strftime("%FT%T"),flush=True)
            if spec.startswith(("controls:","default:","core:")):
                from nine_defaults import batch
                mode,build,n=spec.split(":")
                batch(build,int(n),held=True,modes=("default","core") if mode=="controls" else (mode,))
                continue
            name,method,build,cap,threshold,seed=spec.split(":")
            assert name in NAMES and (build=="r8scene" or build.startswith("r9"))
            assert method.startswith(("studio.","cascade."))
            assert 1 <= int(cap) <= 1920 and 0 < int(threshold) <= 30
            try:
                glass.neo(name,1920,method,build,cap,threshold,seed,"1")
            except RuntimeError as exc:
                print("dropped",str(exc),flush=True)
                # A supported renderer can legitimately decline a request.
                # Keep its unscored log and continue on to the other cases.
                if str(exc).startswith(("specialization missing ","missing ")):
                    continue
                worker.release()
                raise
    print("done",time.strftime("%FT%T"),flush=True)


if __name__=="__main__":
    main(sys.argv[1:])
