"""Keep a paired capture intact while looking for a quiet window.

Serial driver for registered projects only. One in-memory generator per
project. Every Cycles, export and Neo worker still takes its own FIFO ticket.
No timing, no attempts on existing capture folders and no retry on failure.
"""
import argparse
from contextlib import ExitStack
import sys
import time
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import project_stills as stills
from plan import check, digest, write
from verify_ci import CONTEXT

p = stills.p


class Pair:
    def __init__(self, root, scene, artifacts):
        self.opt = SimpleNamespace(scene=scene, phase="capture", context=CONTEXT, artifacts=artifacts)
        self.out = root / scene / "capture"
        self.doc = dict(scene=scene, phase="capture", status="incomplete", cap=p.CAP,
                        rounds=[], tickets={}, scope="Single visual pair only. Waiting outside FIFO.")
        self.taken = False

    def save(self):
        write(self.out / "summary.json", self.doc)
        print(self.opt.scene, self.doc["status"], self.doc.get('error', ''), flush=True)

    def fail(self, exc):
        self.doc.update(status="stopped", error=f"{type(exc).__name__}: {exc}", stop=stills.stopped(self.out, exc))
        self.save()

    def prepare(self, stack):
        self.out.mkdir(parents=True)
        self.save()
        tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=self.out, prefix=".scratch-"))
        self.gen = stills.capture_stages(self.opt, self.out, Path(tmp), self.doc)
        stack.callback(self.gen.close)
        try:
            self.ctx = next(self.gen)
            self.doc["status"] = "waiting_outside_fifo"
            self.doc["staged_inputs"] = self.hashes()
            self.save()
            return True
        except Exception as exc:
            self.fail(exc)
            return False

    def hashes(self):
        return {layer: {str(item.relative_to(path)): digest(item) for item in sorted(Path(path).rglob('*'))
                        if item.is_file()} for layer, path in self.ctx.layers.items()}

    def finish(self):
        check(not self.taken, "candidate already attempted")
        self.taken = True
        try:
            p.check_space(self.out)
            check(self.doc["staged_inputs"] == self.hashes(), "geometry changed")
            arm = self.doc["rounds"][0]["arms"]["cycles"]
            for ext in ("rgb", "png"):
                check(arm[ext+"_sha256"] == digest(self.out / ("round-1/cycles/frame."+ext)), "Cycles film changed")
            for name, evidence in self.doc["tickets"].items():
                check(digest(self.out / "tickets" / name / "lease.json") == evidence["sha256"], "ticket changed")
            stills.check_build(self.doc)
            check(next(self.gen, None) is None and self.doc["status"] == "captured", "unexpected second yield")
            self.save()
        except Exception as exc:
            self.fail(exc)


def wait_for_slot(root, maximum, sample, occupied):
    # Wall time spent here never consumes or reserves a GPU ticket.
    start = time.monotonic()
    readings = []
    quiet = 0
    while time.monotonic() - start < maximum:
        p.check_space(root)
        load = sample()
        check(0 <= load <= 100, "invalid utilization")
        busy = occupied()
        quiet = quiet + 1 if load <= 35 and not busy else 0
        readings.append([time.time(), load, bool(busy)])
        if quiet >= 6:
            return True, readings
        time.sleep(1)
    return False, readings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True, type=Path)
    parser.add_argument('--artifacts', required=True, type=Path)
    parser.add_argument('--wait', type=int, default=1800, help='passive seconds before deferring all unstarted workers')
    parser.add_argument('scenes', nargs='+', choices=sorted(p.SCENES))
    args = parser.parse_args()
    root = args.batch.resolve()
    check(not root.is_relative_to(CONTEXT) and args.wait > 0, "bad acquisition location or window")
    root.mkdir(exist_ok=True)
    check(len(set(args.scenes)) == len(args.scenes), "duplicate scene")
    pairs = [Pair(root, scene, args.artifacts.resolve()) for scene in args.scenes]
    check(all(not pair.out.exists() for pair in pairs), "no replay")
    lease = p.studio_fifo(CONTEXT)
    with ExitStack() as stack:
        pending = []
        for pair in pairs:
            p.check_space(root)
            if pair.prepare(stack):
                pending.append(pair)
        for i, pair in enumerate(pending):
            ready, samples = wait_for_slot(root, args.wait, stills.load_percent, lease.competitors)
            write(pair.out / 'waiting.json', dict(ready=ready, samples=samples))
            if not ready:
                for waiting in pending[i:]:
                    waiting.doc.update(status="busy_before_launch", stop=dict(kind="busy_before_launch",
                                                                            ticket_requested=False, replay=False))
                    waiting.save()
                break
            pair.finish()


if __name__ == '__main__':
    main()
