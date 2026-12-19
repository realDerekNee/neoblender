"""Wrap one local job with the core benchmark's atomic flock + shlock lease."""
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
from quiet import lease, owns, wait_for_slot


def renderers(exclude=None):
    rows = subprocess.check_output(['ps','-ax','-o','pid=,ppid=,comm='],text=True)
    processes = [line.split(None,2) for line in rows.splitlines()]
    children = {str(exclude)}
    for _ in range(3):
        children.update(pid for pid, parent, _ in processes if parent in children)
    names = {'neoblender','hb','hyperblend','blender','Blender','gpu_bench','core_bench','ffmpeg'}
    return {(pid,Path(command).name) for pid, _,command in processes if pid not in children and
            (Path(command).name in names or '/target/' in command and '/.worktrees/' in command)}


def main(command):
    start = time.monotonic()
    while True:
        with lease() as holder:
            if holder is not None and owns(holder) and not renderers():
                print(time.strftime('%H:%M:%S'), 'locked, waited %.2fs' % (time.monotonic()-start),
                      'load', os.getloadavg()[0], file=sys.stderr, flush=True)
                t = time.monotonic()
                collisions = set()
                with subprocess.Popen(command) as child:
                    while child.poll() is None:
                        try:
                            child.wait(timeout=.45)
                        except subprocess.TimeoutExpired:
                            collisions.update(renderers(child.pid))
                            if not owns(holder):
                                collisions.add(('lock','lost'))
                print('wall %.3fs' % (time.monotonic()-t), 'overlap', sorted(collisions),
                      file=sys.stderr, flush=True)
                return child.returncode or (75 if collisions or not owns(holder) else 0)
        wait_for_slot()


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
