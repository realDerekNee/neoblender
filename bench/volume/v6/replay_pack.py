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


def pack(out, tag, checkpoint=False):
    proof = out / "proof"
    if checkpoint:
        from progress import verify_progress

        assert verify_progress(proof) < 39
        dest = out / "Replay-checkpoint.zip"
    else:
        verify(proof)
        dest = out / "Replay-39.zip"
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_STORED) as packet:
        if checkpoint:
            packet.writestr(
                "CHECKPOINT",
                "Only frames with eight valid seeds enter paired scoring. See proof/index.csv.\n",
            )
        for p in [v / "check_capture.py", v / "verify_six.py", v / "progress.py", v.parent / "score.py"]:
            packet.write(p, p.name)
        packet.writestr(
            "读我.txt",
            "有标签的复核包。请在完成匿名对照后再看。解压后安装 NumPy、SciPy 与 Pillow，运行 python3 check_capture.py。断点包用 python3 progress.py proof 复算时间表，完整包用 python3 verify_six.py proof。frames 包含全部 39 张原生成片、首半组参考和双方的场景源文件。仅在完成 8 批的帧中另有后半组与 2048 spp AgX 参考图。glass.npz 保存原始线性测量窗口与凹月噪声试验窗口。完整 256 spp 批次的线性图留在实验机。\n",
        )
        for p in [proof / "glass.npz", *sorted(proof.rglob("*.csv"))]:
            packet.write(p, str(p.relative_to(out)))
        finished = {(r["scene"], int(r["frame"])) for r in read(proof, "timing")}
        for row in read(proof, "first-half"):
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
                if (n, i) in finished or filename not in ("2048.png", "B.png"):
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
            assert job in ("pack", "checkpoint")
            pack(out, "final", job == "checkpoint")
