"""Recheck the R2 physical controls on a fuzz probe with verified reference reuse."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from paired import AUDIT, HERE, lease, accept


def stage(out, cycles_from, binary, batch):
    rec = dict(binary=binary, revision=(AUDIT/(binary+".sha")).read_text().strip(),
               profiles=["physics"], dark=False, mirror=False)
    out.mkdir(parents=True)
    reference = cycles_from/"cycles/physics"
    if json.loads((reference/"plan.json").read_text()) != json.loads(json.dumps(accept.plan("physics"))):
        raise ValueError("Cycles plan differs")
    shutil.copytree(reference, out/"cycles/physics")
    (out/"manifest.json").write_text(json.dumps([rec]))
    def execute():
        subprocess.run([sys.executable, str(HERE/"common.py"), str(out), str(cycles_from),
                        binary, "--child"], check=True)
    batch.append(execute)
    return rec


def check(out, cycles_from, binary):
    jobs = []
    rec = stage(out, cycles_from, binary, jobs)
    with lease():
        for job in jobs:
            job()
    return accept.report(out, rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("cycles_from", type=Path)
    p.add_argument("binary")
    p.add_argument("--child", action="store_true")
    args = p.parse_args()
    if args.child:
        accept.execute(args.binary, args.out/args.binary, ["physics"], parent_lease=True)
    else:
        sys.exit(0 if check(args.out, args.cycles_from, args.binary) else 1)
