"""Only the first 80 frames. Preserve the partial measurements without applying the final gate."""

from statistics import mean
import json
import numpy as np
from preview14 import frames
import review14
from review14 import g, references, p, luma


def preview():
    target = references("attic", True)
    numbers = []
    prior = {}
    choice = None
    for i, (old, new) in enumerate(zip(frames("base"), frames("new"), strict=True)):
        if i not in target:
            continue
        ref = target[i]
        row = {"frame": i}
        for name, image in (("base", old), ("new", new)):
            result = g.assess6.metrics(image, ref, "attic")[0]
            row[name + "_psnr"] = float(result["psnr"])
            row[name + "_ssim"] = float(result["ssim"])
            err = luma(image) - luma(ref)
            row[name + "_tmae"] = g.avg(abs(err - prior[name])) if i - 1 in target else ""
            row[name + "_roi"] = g.avg(abs(err[g.box]))
            prior[name] = err
        delta = row["new_psnr"] - row["base_psnr"]
        row["delta"] = delta
        if choice is None or delta < choice[0]:
            choice = (delta, i, ref, old, new)
        numbers.append(row)
    assert i == 79 and [x["frame"] for x in numbers] == [16, 17, 30, 31, 59, 60, 76, 77]
    folder = p / "preview"
    folder.mkdir(exist_ok=True)
    g.save(folder / "first80.csv", numbers)
    delta, i, ref, old, new = choice
    err = np.square(new - ref.astype("f")).sum(axis=2) - np.square(old - ref.astype("f")).sum(axis=2)
    review14.p = folder
    review14.explain["space"] = "前 80 帧中 PSNR 相对最低的参考点"
    rec = review14.screenshot("attic", "space", i, f"{delta:+.3f} dB", ref, old, new, err)
    (folder / "first80.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(rec)
    print("preview only, no official grades")
    for metric in ("psnr", "ssim", "tmae", "roi"):
        print(
            metric,
            [
                mean(
                    x[a + "_" + metric]
                    for x in numbers
                    if x[a + "_" + metric] != "" and (metric != "roi" or x["frame"] == 16)
                )
                for a in ("base", "new")
            ],
        )


if __name__ == "__main__":
    preview()
