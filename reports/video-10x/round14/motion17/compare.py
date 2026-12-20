"""Recompute the integrated R11 physical.py per-frame and RMS gates, before encoding."""

import csv
import hashlib
from io import StringIO
import json
import sys
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from prepare import audit, docs, git, integrated, root

integrated_files = root.parents[1] / "neoblender-renderer/integrated/r11/physics/motion"
channels = ("reference", "still", "candidate")


def stats(key, radius, frames):
    ref, base, candidate = [frames[k][..., :3].astype(float) for k in channels]
    base -= ref
    candidate -= ref

    def psnr(e):
        return 20 * np.log10(255 / np.sqrt(np.mean(e * e, axis=(1, 2, 3))))

    def rms(e):
        return float(np.sqrt(np.mean(np.diff(e, axis=0) ** 2)))

    p, q = psnr(base), psnr(candidate)
    rows = []
    for i in range(17):
        row = dict(branch=key, radius=radius, frame=i, still_db=p[i], candidate_db=q[i], passed=q[i] >= p[i])
        for tag, e in (("still", base), ("candidate", candidate)):
            row[tag + "_central_mae"] = np.mean(abs(e[i, 32:96, 48:144]))
            mask = np.max(abs(ref[i] - ref[i - 1]), -1) > 16 if i else None
            row[tag + "_moving_mae"] = np.mean(abs(e[i][mask])) if i and mask.any() else ""
            row[tag + "_rms"] = rms(e[i - 1 : i + 1]) if i else ""
        rows.append(row)
    info = dict(
        match=int(sum(q >= p)),
        still_db=float(p.mean()),
        candidate_db=float(q.mean()),
        still_rms=rms(base),
        candidate_rms=rms(candidate),
        ratio=rms(candidate) / rms(base),
        ok=bool(np.all(q >= p) and rms(candidate) <= 1.1 * rms(base)),
    )
    return rows, info


def capture(key, verify):
    path = docs / (key + "-motion.zip")
    if not path.exists() and not verify:
        pending = path.with_suffix(".partial")
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as blob:
            for radius in (16, 0):
                sub = f"radius{radius}"
                if key == "integrated":
                    name = "video-10x" if radius else "radius0"
                    source = integrated_files / name
                    summary = git(
                        "show",
                        integrated
                        + ":reports/renderer-integrated/r11/physics/motion/"
                        + name
                        + "/summary.json",
                    )
                    assert json.loads((source / "summary.json").read_text()) == json.loads(summary)
                    blob.writestr(sub + "/summary.json", summary)
                else:
                    source = docs / key / sub
                for name in [x + ".rgba" for x in channels] + ["log.txt"]:
                    blob.write(source / name, sub + "/" + name)
        pending.rename(path)
    return path


def csv_output(name, rows, verify):
    f = StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    file = docs / name
    if verify:
        assert f.getvalue() == file.read_text()
    else:
        file.write_text(f.getvalue())


def main(verify):
    jobs = {}
    for receipt in sorted(docs.glob("receipt-*.json")):
        data = json.loads(receipt.read_text())
        assert data["source"] == audit and data["scorer"] == integrated
        assert data["scene"] == hashlib.sha256((docs / "motion.json").read_bytes()).hexdigest()
        assert data["lease"]["exclusive"] and 0 < data["lease"]["wall"] < 240
        for j in data["jobs"]:
            assert j["flags"]["PHYS_SPEC"] == f"{j['radius']},queue1"
            assert (j["branch"], j["radius"]) not in jobs
            jobs[j["branch"], j["radius"]] = j
    summary, times, differences, original = [], [], [], {}
    for key in ["integrated", *sorted({k for k, _ in jobs})]:
        with ZipFile(capture(key, verify)) as blob:
            for radius in (16, 0):
                sub = f"radius{radius}/"
                data = {t: blob.read(sub + t + ".rgba") for t in channels}
                frames = {t: np.frombuffer(b, "u1").reshape(17, 128, 192, 4) for t, b in data.items()}
                rows, info = stats(key, radius, frames)
                if key == "integrated":
                    assert info == json.loads(blob.read(sub + "summary.json"))
                    original[radius] = frames
                else:
                    job = jobs[key, radius]
                    for t in channels:
                        assert hashlib.sha256(data[t]).hexdigest() == job["sha"][t]
                        delta = abs(frames[t].astype("i2") - original[radius][t])
                        differences.append(
                            dict(
                                branch=key,
                                radius=radius,
                                stream=t,
                                exact_frames=int((delta.max(axis=(1, 2, 3)) == 0).sum()),
                                max_channel=int(delta.max()),
                                differing=int(np.count_nonzero(delta)),
                                mean_rgb=float(delta[..., :3].mean()),
                            )
                        )
                summary.append(dict(branch=key, radius=radius, **info))
                times.extend(rows)
                print(key, radius, info)
    csv_output("summary.csv", summary, verify)
    csv_output("frames.csv", times, verify)
    if jobs:
        csv_output("pixel-deltas.csv", differences, verify)


if __name__ == "__main__":
    main("--verify" in sys.argv)
