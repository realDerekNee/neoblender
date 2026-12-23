"""Development-set controls only. No held-out input or renderer calls this analysis."""

from pathlib import Path
import sys, struct
import numpy as np
from PIL import Image
from capture import base, film, here
from evidence import table, load
from regions import old, refs
from audit import rgb, offsets, blocks
from lease import root, blender, run, examples, reference


def rerun():
    # Run before looking at any held-out images. Rebuild the original release
    # in target/vol4/old for matched old/current product and glass controls.
    previous = base / "old/target/release/examples"
    for folder, script, spp in [
        ("diag", here.parent / "v3/probe_blender.py", 512),
        ("lobes", here / "lobes_blender.py", 768),
    ]:
        d = base / folder
        d.mkdir(exist_ok=False)
        run(
            [
                blender,
                "-b",
                "--factory-startup",
                "-t",
                4,
                "--python-exit-code",
                1,
                "--python",
                script,
                "--",
                root / "hero/crescent/scene.json",
                d,
                1920,
                spp,
                704,
                570,
            ],
            d / "diag.log",
        )
    original = (here.parent / "v3/flask.nb").read_text()
    for label, src in [
        ("flask_old", original),
        ("flask_a", original.replace("transmission=1", "transmission=1,alpha=1")),
    ]:
        d = base / label
        d.mkdir(exist_ok=False)
        (d / "frame.nb").write_text(src)
        if label == "flask_old":
            run(
                [previous / "gpu_bench", "still", d / "frame.nb", 1920, 1080, 128, 1, d],
                d / "raw.log",
                DENOISE="0",
            )
            dst = root / "flask_orig.nb"
            if not dst.exists():
                dst.write_text(src)
            assert dst.read_text() == src
            reference("flask_orig", 1920, 128, 1, "check")
        else:
            run([previous / "volume_frames", 1920, 112, d / "frame.nb"], d / "cost.txt")
    for name in ("crescent", "rose_feet"):
        d = base / "paired" / name
        d.mkdir(parents=True, exist_ok=False)
        path = (here.parent / "v3" if name == "crescent" else here) / (name + ".nb")
        (d / "old.nb").write_bytes(path.read_bytes())
        run([previous / "volume_frames", 1920, 208, d / "old.nb"], d / "cost.log")
    d = base / "prism"
    d.mkdir(exist_ok=False)
    for label in ("prism_full", "prism_analytic"):
        run(
            [examples / "gpu_bench", "still", root / (label + ".nb"), 320, 180, 512, 1, d],
            d / "prism.log",
            DENOISE="0",
        )


def passes(path):
    """Read the in-house uncompressed 32-bit Blender multilayer 96 x 96 crop only."""
    d = path.read_bytes()
    assert d[:4] == bytes.fromhex("762f3101")
    i = 8

    def string():
        nonlocal i
        j = d.index(0, i)
        s = d[i:j].decode()
        i = j + 1
        return s

    def word():
        nonlocal i
        v = struct.unpack_from("<I", d, i)[0]
        i += 4
        return v

    parts = []
    while d[i]:
        desc = {}
        while key := string():
            string()
            size = word()
            desc[key] = i
            i += size
        parts.append(desc)
    f = i + 1
    result = {}
    for j, attrs in enumerate(parts):
        assert d[attrs["compression"]] == 0
        i = attrs["channels"]
        names = []
        while n := string():
            names.append(n)
            assert word() == 2
            i += 12
        x0, y0, x1, y1 = struct.unpack_from("<4i", d, attrs["dataWindow"])
        w = x1 + 1 - x0
        h = y1 + 1 - y0
        assert w == h == 96
        arr = np.full((h, len(names), w), np.nan, np.float32)
        for row in np.frombuffer(d, np.dtype("<u8"), h, f):
            i = int(row)
            assert word() == j
            y = word() - y0
            size = word()
            assert size == 4 * w * len(names) and 0 <= y < h
            arr[y] = np.frombuffer(d, np.dtype("<f4"), size // 4, i).reshape(-1, w)
        f += h * 8
        assert np.isfinite(arr).all()
        result.update({n.split(".", 1)[1]: arr[:, k] for k, n in enumerate(names)})
    return result


def controls(out):
    rows = []
    for file in sorted((base / "lobes").glob("*.exr")):
        exr = passes(file)
        rows.append(
            dict(
                control=file.stem,
                **{k: float(z[42:54, 40:52].mean()) for k, z in exr.items() if k.endswith(".R")},
            )
        )
    table(out / "lobes.csv", rows)

    def patch(p, cut):
        with Image.open(p) as image:
            q = np.asarray(image.convert("RGB"), np.float32)[cut]
            return dict(zip("RGB", q.mean(axis=(0, 1))))

    table(
        out / "diagnosis.csv",
        [
            dict(control=p.stem, **patch(p, np.s_[42:54, 40:52]))
            for p in sorted((base / "diag").glob("*.png"))
        ],
    )
    d = base / "prism" if (base / "prism").exists() else base / "test5"
    prism = []
    for n in ["prism_full", "prism_analytic"]:
        for version, p in [
            ("v3", old.parent / n / (n + "_512spp.png")),
            ("v4", d / (n + "_512spp.png")),
            ("cycles", root / "optics" / n / "reference-1024.png"),
        ]:
            prism.append(dict(shape=n, version=version, **patch(p, np.s_[80:100, 156:164])))
    table(out / "prism.csv", prism)
    paired = []
    for n in ["crescent", "rose_feet"]:
        r = rgb(refs(n))
        d = base / "paired" / n
        assert (d / "old.nb").read_bytes() == (film / n / "035.nb").read_bytes()
        lines = [
            s for s in (d / "cost.log").read_text().splitlines() if ".png metal oidn-quality-metal " in s
        ]
        assert len(lines) == 1
        for label, path, ms in [
            ("old", d / "old.png", float(lines[0].split()[-2])),
            ("current", film / n / "035.png", load(film / n / "cost.jsonl")[0]["total"]),
        ]:
            a = rgb(path)
            paired.append(
                dict(
                    scene=n,
                    version=label,
                    elapsed=ms / 1000,
                    mae=abs(a - r).mean(),
                    outliers=int((abs(a - r).max(axis=2) > 24).sum()),
                    **offsets(a, r),
                )
            )
    table(out / "paired.csv", paired)


def ablation(out):
    # Optional log of the intermediate R&D builds, never used for acceptance.
    n = "crescent"
    ref = rgb(refs(n))
    rows = []
    for folder, label in [
        (old, "v3"),
        (base / "test1", "scalar"),
        (base / "test2", "scalar+escape"),
        (base / "test3", "rgb"),
        (base / "test4", "rgb64+mesh"),
        (base / "test5", "rgb128+residual"),
        (film, "locked"),
    ]:
        src = folder / n / "035.png"
        assert src.with_suffix(".nb").read_bytes() == (old / n / "035.nb").read_bytes()
        a = rgb(src)
        delta = blocks(a - ref)
        t = next(x for x in load(folder / n / "cost.jsonl") if int(x["name"]) == 35)
        rows.append(
            dict(
                version=label,
                spp=t["spp"],
                time=t["total"] * 0.001,
                primary=delta[51, 62, 0],
                lower=delta[56, 65, 0],
                outliers=int((abs(a - ref).max(axis=2) > 24).sum()),
                **offsets(a, ref),
            )
        )
    table(out / "ablation.csv", rows)


if __name__ == "__main__":
    if sys.argv[1] == "render":
        rerun()
    else:
        controls(Path(sys.argv[1]))
        if (base / "test1").exists():
            ablation(Path(sys.argv[1]))
