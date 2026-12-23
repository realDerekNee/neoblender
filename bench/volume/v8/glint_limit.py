"""Border-only OIDN stress test. Never merge border timings with full-frame timings."""

import session8 as s
from session8 import base, slot
from references import key, root
import json
from peaks import peaks, pair
from inspect_stages import glass
from PIL import Image
from evidence import table

dest = base / "glint-crops"
dest.mkdir(exist_ok=True)
n = "perfume"
params = [(128, 100), (256, 100), (512, 100), (1024, 100), (2048, 100), (2048, 25)]


def run():
    s.align(n)
    src = (slot.v / "adaptive_blender.py").read_text()
    src = src[: src.index("started = time.monotonic()")]
    src = src.replace(
        "    t0 = time.perf_counter()",
        """    r = sc.render
    r.use_border = r.use_crop_to_border = True
    r.border_min_x = (864.25 / 1920)
    r.border_max_x = (1120.25 / 1920)
    r.border_min_y = 1 - (672 - 0.25) / 1080
    r.border_max_y = 1 - (288 - 0.25) / 1080
    t0 = time.perf_counter()""",
    )
    src += "\nfor item in jobs:render(item)\n"
    fn = dest / "border.py"
    fn.write_text(src)
    tasks = [
        [
            n,
            i,
            cap,
            q / 10000,
            str(root / "hero" / key(n, i) / "scene.json"),
            str(dest / f"{i}-{cap}-{q}.png"),
        ]
        for i in [31, 36, 6]
        for cap, q in params
    ]
    ledger = dest / "observed.jsonl"
    done = set(ledger.read_text().splitlines()) if ledger.exists() else set()
    while todo := [j for j in tasks if j[-1] not in done]:
        jobs = todo[:3]
        manifest = dest / "jobs.json"
        manifest.write_text(json.dumps(jobs))
        data, _ = slot.dispatch(
            [
                slot.lease.blender,
                "-b",
                "--factory-startup",
                "-t",
                "4",
                "--python-exit-code",
                "1",
                "--python",
                fn,
                "--",
                manifest,
            ],
            dest / "blender.log",
        )
        assert len([l for l in data.splitlines() if l.startswith("R7CY ")]) == len(jobs)
        for j in jobs:
            assert Image.open(j[-1]).size == (256, 384)
            with ledger.open("a") as f:
                print(j[-1], file=f)
            done.add(j[-1])
        score()


def score():
    rows = []
    for i in [31, 36, 6]:
        box = glass[(n, i)]
        ref = peaks(root / "hero" / key(n, i) / "reference-2048.png", box)
        x, y, w, h = box
        for cap, q in params:
            src = dest / f"{i}-{cap}-{q}.png"
            if src.exists():
                a = peaks(src, (x - 864, y - 288, w, h))
                rows.append(
                    dict(
                        frame=i,
                        cap=cap,
                        threshold=q / 10000,
                        glints=len(a),
                        ref=len(ref),
                        match=len(pair(a, ref, 1)),
                    )
                )
    table(dest / "peaks.csv", rows)
    print("glints", rows[-3:], flush=True)


if __name__ == "__main__":
    run()
