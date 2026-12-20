"""Labelled, lossless pixel evidence. Keep separate from both blind orders."""

from pathlib import Path
import sys
import zipfile
import numpy as np
from PIL import Image

from references import base as old, root, key
from convergence import points
from check_capture import glass
from verify_six import read, verify

v = Path(__file__).parent
base = Path("target/vol6")


def samples(d):
    a = {}
    for n in ("rose_feet", "perfume", "crescent"):
        x, y, _ = points[n]
        cy = root / "hero" / n
        a[n + "_cycles"] = np.stack(
            [
                np.load(cy / f"sample{i:03d}.npy", mmap_mode="r")[::-1][y - 36 : y + 48, x - 36 : x + 48]
                for i in range(8)
            ]
        )
        trials = {"R5": old / "converge", "final": base / "final/raw"}
        if n == "rose_feet":
            trials["final-fused"] = base / "final/fusion"
        for version, path in trials.items():
            a[n + "_" + version] = np.stack(
                [
                    np.memmap(
                        path / n / f"series-{i}.aov", mode="r", dtype="<f4", offset=8, shape=(128, 128, 3)
                    )[22:106, 22:106]
                    for i in range(4)
                ]
            )
    roots = {"R4-208": Path("target/vol4/repeat/current"), "R5-176": old / "sight176"}
    for r in read(d, "noise"):
        if r["scene"] != "crescent" or r["region"] != "fold":
            continue
        path = roots.get(r["version"], base / r["version"])
        pair = []
        x, y = int(r["x"]), int(r["y"])
        # Eight pixels of real context on each side exceed the filter's support.
        for seed in r["seeds"].split("/"):
            (src,) = (path / seed / "crescent").glob("*spp.png")
            with Image.open(src) as im:
                pair.append(np.asarray(im.convert("RGB"))[y - 8 : y + 154, x - 8 : x + 134].copy())
        a[r["version"] + "_" + r["seeds"].replace("/", "_")] = np.stack(pair)
    np.savez_compressed(d / "glass.npz", **a)
    glass(d)


def pack(out, tag):
    proof = out / "proof"
    verify(proof)
    dest = out / "Replay-39.zip"
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_STORED) as packet:
        for p in [v / "check_capture.py", v / "verify_six.py", v.parent / "score.py"]:
            packet.write(p, p.name)
        packet.writestr(
            "读我.txt",
            "有标签的复核包。请在完成匿名对照后再看。解压后安装 NumPy、SciPy 与 Pillow，运行 python3 check_capture.py。仅复算时间表可运行 python3 verify_six.py proof。frames 每组含原生成片、两张 1024 spp 与一张 2048 spp 的 AgX 参考图，以及双方的场景源文件。glass.npz 保存原始线性测量窗口与凹月噪声试验窗口。完整 256 spp 批次的线性图留在实验机。\n",
        )
        for p in [proof / "glass.npz", *sorted(proof.rglob("*.csv"))]:
            packet.write(p, str(p.relative_to(out)))
        for row in read(proof, "timing"):
            n, i = row["scene"], int(row["frame"])
            src = base / tag / n / f"{i-1:03d}.png"
            ref = root / "hero" / key(n, i)
            prefix = f"frames/{n}-{i:02d}/"
            for filename, path in {
                "film.nb": src.with_suffix(".nb"),
                "reference.nb": ref / (ref.name + ".nb"),
                "native.png": src,
                "2048.png": ref / "reference-2048.png",
                "A.png": ref / "reference-1024.png",
                "B.png": ref / "holdout.png",
            }.items():
                packet.write(path, prefix + filename)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        print(dest, dest.stat().st_size, len(z.namelist()))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for job in sys.argv[2:]:
        if job == "samples":
            samples(out / "proof")
        else:
            assert job == "pack"
            pack(out, "final")
