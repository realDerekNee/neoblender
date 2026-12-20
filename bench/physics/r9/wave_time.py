"""Time the exact R8 Wave snapshots with balanced order, one process per 12 frames."""
import csv
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

from prepare import ROOT, WORK

def run(checkout, binary, frames, dest, count):
    sys.path.insert(0, str(checkout / "bench/material_nodes"))
    import animation, render, sequence_speed
    assert not animation.lease() and int(Path(os.environ["NB_BENCH_LOCK"]).read_text()) == os.getppid()
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    animation.BINARY = render.BINARY = binary
    with tempfile.TemporaryDirectory(dir=WORK) as folder, dest.open("x") as f:
        root = Path(folder)
        seq, spp = sequence_speed.prepare(frames, root)
        assert seq == list(range(1,13)) and spp == 64
        for block in range(count):
            for pos, mode in enumerate("0110" if block % 2 == 0 else "1001"):
                kind = "graph" if mode == "1" else "fixed"
                log = io.StringIO()
                with patch.dict(os.environ, NB_DEBUG="1", NB_COMPILE_NODES=mode), redirect_stdout(log):
                    start = time.perf_counter()
                    animation.render_frames(root / kind, seq, spp, 117, probe=False)
                    elapsed = (time.perf_counter()-start)*1000
                text = log.getvalue()
                assert text.count("material nodes: specialized") == 12*int(mode)
                metrics = {k: [float(x) for x in re.findall("hb: "+k+r"\s+([\d.]+) ms", text)]
                           for k in ("metal init", "upload", "gpu render", "gpu kernel")}
                assert all(len(v) == 12 for v in metrics.values()), text[:500]
                for i,frame in enumerate(seq):
                    data = json.loads((root/kind/f"{frame:06d}/render.json").read_text())
                    assert data["binary_sha256"] == digest and data["compilation"] == mode
                    row = dict(block=block,order=pos,kind=kind,frame=frame,mode=mode,
                               ms=data["ms"][0],trace_ms=data["trace_ms"][0],
                               init=metrics["metal init"][i],upload=metrics["upload"][i],
                               gpu=metrics["gpu render"][i],kernel=metrics["gpu kernel"][i],
                               batch_ms=elapsed,binary=digest)
                    if not (block or pos or i):
                        writer = csv.DictWriter(f,fieldnames=row,lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
                print(block,pos,kind,round(elapsed,2),round(sum(metrics["metal init"]),2),flush=True)

if __name__ == "__main__":
    run(*(Path(a).resolve() for a in sys.argv[1:5]),int(sys.argv[5]))
