"""Preceding 80-spp pilot missed the phone detail floor on F16 even at cap 4096."""

from session8 import align, base
from search8 import check, prepare, order
import trial
import sys


def run(src):
    n = "phone"
    align(n)
    # This second grid uses the largest supported geometry pilot.
    for cap in (640, 1024, 2048, 4096):
        tag = src + f"-{cap}-96"
        prepare(src, tag)
        while True:
            seen, failed = check(n, tag)
            if failed:
                print(tag, "failed", failed, flush=True)
                break
            todo = [i for i in order if i not in seen]
            if not todo:
                print(tag, "passed", flush=True)
                break
            trial.run(tag, "study", n, cap, 96, 7, todo[:7] if seen else [16, 60])
        if not failed:
            break


if __name__ == "__main__":
    run(sys.argv[1])
