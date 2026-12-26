"""One FIFO diagnostic ticket. Blank timing fields: never a render benchmark."""
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clients import Monitor
import project_stills as s
from engine import flags
from plan import check, data, digest, write
from verify_ci import CONTEXT


def run(base, tool, key, label, name):
    meta = data(base / key / "export.json")
    job = meta["parts"][label]
    buf = base / key / (label + ".bin")
    check(digest(buf) == job["sha256"], "changed vertices")
    blocks = job["descriptors"]
    counts = [p["triangles"] for p in blocks]
    start = blocks[0]["start"]
    check(len(counts) <= 2 and all(b["start"] == start + 96 * sum(counts[:i])
                                  for i, b in enumerate(blocks)), "nonconsecutive triangle blocks")
    out = base / name
    out.mkdir()
    arg = [tool, buf, meta["bytes"], start, counts[0], counts[1] if len(counts) == 2 else 0]
    write(out / "source.json", dict(descriptors=blocks, vertices=digest(buf), executable=digest(tool),
                                    export=digest(base / key / "export.json"), scene=key, label=label))
    env = flags(out)
    env.update(s.FLAGS)
    with Monitor(out / "clients.jsonl", interval=0.12) as watch:
        time.sleep(1.3)
        with s.p.CheckedQueue(CONTEXT, out).take("probe-"+label) as ticket:
            try:
                log = ticket.call("native", arg, env)
            finally:
                time.sleep(.8)
            check("NB_REVIEW_DEVICE rt=1 limit_ms=100" in log and not s.FAULT.search(log), "guard")
            rows = re.findall(r"^BUILD .*? ms=([0-9.]+) status=4$", log, re.M)
            guard, = re.findall(r"NB_REVIEW_COMMANDS count=(\d+) peak_ms=([0-9.]+) submitted=(\d+)", log)
            check(len(rows) == int(guard[0]) == int(guard[2]) == 34 and
                  abs(max(map(float, rows)) - float(guard[1])) < .00001, "missing commands")
            print(key, label, guard)


if __name__ == "__main__":
    root, exe, scene, label, name = sys.argv[1:]
    run(Path(root).resolve(), Path(exe).resolve(), scene, label, name)
