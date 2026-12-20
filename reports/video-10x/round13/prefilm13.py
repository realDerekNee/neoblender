"""Pre-encode diagnostics for the pinecone control. Never used to waive the encoded gate."""

from hashlib import sha256
import sys
from io import BytesIO
from zipfile import ZipFile
from PIL import Image
import numpy as np
from score13 import p, t, r, q, g, read
from ledger13 import save
from statistics import mean


def calc(rgb, ref):
    luma = g.assess6.luma
    return g.avg(abs(luma(rgb.astype("f")) - luma(ref.astype("f")))[g.box])


def main():
    verify = "--verify" in sys.argv
    old = read(t / "cone-64.json")
    frames = (16, 103, 229)
    target = {}
    for i in frames:
        with ZipFile(t / f"cone-truth-{g.ids.index(i) // 5}.zip") as arc:
            target[i] = np.asarray(Image.open(BytesIO(arc.read(f"{i:03}.png"))).convert("RGB"))
    table = []
    for tag in ["64"] + [path.name.split("-")[1] for path in sorted(p.glob("cone-*-result.csv"))]:
        baseline = tag == "64"
        path = (t / "cone-frames.csv") if baseline else p / f"cone-{tag}-frames.csv"
        encoded = {
            int(a["frame"]): float(a["roi"])
            for a in q.table(path)
            if a["method"] == ("base" if baseline else "new")
        }
        groups = old["native"]["groups"] if baseline else read(p / f"cone-{tag}.json")["groups"]
        values = {}
        for i in frames:
            file = p / (f"cone-F{i:03}-0.png" if baseline else f"cone-{tag}-raw{i:03}.png")
            if not baseline and not verify and not file.exists():
                Image.frombytes("RGBA", (1920, 1080), (r / f"cone-{tag}/G{i:03}.rgba").read_bytes()).save(
                    file
                )
            rgba = Image.open(file).convert("RGBA")
            assert sha256(rgba.tobytes()).hexdigest() == groups[i // 20]["frames"][i % 20]["sha"]
            values[i] = calc(np.asarray(rgba.convert("RGB")), target[i])
        before = mean(values.values())
        after = mean(encoded[i] for i in frames)
        if baseline:
            pre, post = before, after
        table.append(
            dict(
                method=tag,
                **{f"F{i:03}": values[i] for i in frames},
                raw=before,
                encoded=after,
                raw_delta=before - pre,
                encoded_delta=after - post,
            )
        )
    save(p / "cone-before-encoding.csv", table)


if __name__ == "__main__":
    main()
