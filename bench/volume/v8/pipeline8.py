"""Record film samples, raw radiance, OIDN and final values without timing them."""

from session8 import base, slot, align
from pathlib import Path
from references import bp, root
from inspect_stages import patch
from branches import zones
from evidence import table
import numpy as np
import sys, subprocess


def render(tag, cap, minimum, seed):
    align("perfume")
    directory = base / tag
    d = directory / f"pipeline-{cap}-{minimum}-{seed}"
    d.mkdir(exist_ok=True)
    jobs = []
    for n, x, y in zones:
        src = base.parent / "vol5/edition" / n / "035.nb"
        if not (d / f"{n}.samples").exists():
            jobs.append([src, d / n, cap, seed])
    if jobs:
        manifest = d / "manifest.txt"
        manifest.write_text("".join(" ".join(map(str, j)) + "\n" for j in jobs))
        flags = dict(NB_DUMP_AOV=str(d / "scratch"), DENOISE="1", NB_VOLUME_PROBE=str(manifest))
        if minimum:
            flags.update(NB_CORE_FOCUS=str(minimum), NB_CORE_PACK="1", NB_ADAPTIVE=".01", NB_DEBUG="1")
        exe = next(directory.glob("neoblender_render-*"))
        data, cost = slot.dispatch(
            [exe, "volume_probe", "--ignored", "--test-threads=1", "--nocapture"],
            d / "log.txt",
            test=True,
            **flags,
        )
        assert data.count("PROBE ") == len(jobs)
    rows = []
    for n, x, y in zones:
        rect = np.s_[y : y + 12, x : x + 12]
        raw = np.memmap(d / f"{n}.aov", "<f4", "r", offset=8, shape=(3, 1080, 1920, 3))[0][rect]
        clean = np.memmap(d / f"{n}.clean", "<f4", "r", shape=(1080, 1920, 3))[rect]
        spp = np.fromfile(d / f"{n}.samples", "<u2").reshape(1080, 1920)[rect]
        dest = d / f"{n}.npz"
        np.savez(dest, raw=raw, clean=clean)
        subprocess.run([bp, slot.v / "ocio_stages.py", dest], check=True)
        film = np.load(dest.with_suffix(".display.npy")).astype(float)
        delivered = patch(d / f"{n}.png", x, y, 12, 12)
        ref = patch(root / "hero" / n / "reference-2048.png", x, y, 12, 12)
        ref0 = np.load(root / "hero" / n / "mean.npy", mmap_mode="r")[::-1][rect]
        for label, z, r in [
            ("raw", raw, ref0),
            ("clean", clean, ref0),
            ("raw8", film[4], ref),
            ("clean8", film[0], ref),
            ("final8", delivered, ref),
        ]:
            diff = z - r
            r0 = dict(
                scene=n,
                tag=tag,
                cap=cap,
                minimum=minimum,
                seed=seed,
                stage=label,
                mean_spp=spp.mean(),
                at_min=(spp == minimum).sum(),
                at_top=(spp == cap).sum(),
                red=z[..., 0].mean(),
                ref_red=r[..., 0].mean(),
                red_delta=diff[..., 0].mean(),
                red_pct=100 * (z[..., 0].mean() / r[..., 0].mean() - 1),
                rgb_rmse=np.sqrt(np.mean(diff**2)),
            )
            print(
                n,
                label,
                round(r0["red_delta"], 4),
                round(r0["red_pct"], 3),
                round(r0["mean_spp"], 1),
                flush=True,
            )
            rows.append(r0)
    table(d / "stages.csv", rows)


if __name__ == "__main__":
    render(sys.argv[1], *map(int, sys.argv[2:]))
