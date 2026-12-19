"""Render independent full-resolution frames, yielding the shared GPU between batches."""

from pathlib import Path
import re, sys, json
from lease import run, root, examples
from products import shot


def render(folder, items, spp):
    # Cost per frame is deliberately measured inside the native program, including
    # scene synthesis, AS upload, trace, denoising and display, before disk I/O.
    snapshots = []
    folder.mkdir(exist_ok=True, parents=True)
    for label, src in items:
        p = folder / f"{label}.nb"
        if p.exists() and p.read_text() != src:
            raise ValueError(f"stale take at {p}")
        p.write_text(src)
        snapshots.append(p)
    output = run([examples / "volume_frames", 1920, spp, *snapshots], folder / "log.txt")
    rows = []
    for s in output.splitlines():
        if not s.startswith(str(folder)):
            continue
        path, device, den, trace, oidn, prep, total, png = s.split()
        assert device == "metal" and den == "oidn-quality-metal"
        rows.append(
            dict(
                name=Path(path).stem,
                spp=spp,
                trace=float(trace),
                denoise=float(oidn),
                prep=float(prep),
                total=float(total),
                png=float(png),
                first=not rows,
            )
        )
    assert len(rows) == len(snapshots)
    with (folder / "cost.jsonl").open("a") as f:
        for row in rows:
            print(json.dumps(row), file=f)
            print(folder, row["name"], round(row["total"], 2), flush=True)


def movie(name, spp, batch):
    folder = root / "film" / name
    table = folder / "cost.jsonl"
    prev = [json.loads(row) for row in table.read_text().splitlines()] if table.exists() else []
    assert 1 <= batch <= 8
    for i, row in enumerate(prev):
        assert row["spp"] == spp and row["name"] == f"{i:03d}"
        assert (folder / f"{i:03d}.nb").read_text() == shot(name, i / 59)
        assert (folder / f"{i:03d}.png").exists()
    assert shot(name, 35 / 59) == (root / (name + ".nb")).read_text()
    for k in range(len(prev), 60, batch):
        render(folder, [(f"{i:03d}", shot(name, i / 59)) for i in range(k, min(60, k + batch))], spp)


def compare(name, spp, tag):
    src = (root / (name + ".nb")).read_text()
    if name == "stage":
        original = src.replace("smoke_steps=24", "smoke_steps=40")
        jobs = [("original", original)]
        jobs.extend((str(n), src.replace("smoke_steps=24", f"smoke_steps={n}")) for n in [8, 16, 24, 64])
        src = original
    else:
        jobs = [("original", src)]
    if name == "perfume":
        jobs.extend(
            [
                ("no_air", re.sub(r"fog=[0-9.]+,", "fog=0,", src)),
                ("no_guide", re.sub(r",liquid_guide=\([^)]+\)", "", src)),
                ("no_indirect", src.replace("volume_bounces=2", "volume_bounces=0")),
                ("no_liquid", re.sub(r",liquid_size=.*\)\)\n", ")\n", src)),
            ]
        )
    jobs.append(("warm", src))
    render(root / tag / name, jobs, spp)


if __name__ == "__main__":
    fn, name, spp, param = sys.argv[1:]
    if fn == "test":
        compare(name, int(spp), param)
    elif fn == "film":
        movie(name, int(spp), int(param))
    else:
        raise ValueError(fn)
