"""Partial reference accounting only. Never sets accepted=True or emits a complete grade."""

import sys
import json
import hashlib
from statistics import mean
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image
from score12 import g, p, r, read, prior, delivery

key = "cloister"
tag = "cloister-partial"
root = r / "cloister-ref256"


def tables(verify):
    # Keep only complete per-pair receipts from the original program. Never read the rejected adapter frames.
    rows = []
    sessions = read(key + "-sessions")
    pair_ids = g.ids[::2][: len(sessions) - 3]
    assert 3 <= len(pair_ids) < 10
    for i in pair_ids:
        if verify:
            rec = read(tag + "-references")["pairs"][str(i)]
        else:
            rec = json.loads((root / f"R12-cloister-truth-{i:03}.json").read_text())
        assert sum(j["finished"] for j in rec["jobs"]) == 2 and all(
            j["spp"] == 256 and j["count"] <= 2 for j in rec["jobs"]
        )
        assert rec["meter"] == sessions[3 + len(rows)] and rec["meter"]["task"].endswith(f"-truth-{i:03}")
        rows.append(rec)
    for idx, m in enumerate(sessions):
        prior.q.check_lock(m)
        if idx >= 2:
            assert m["deadline_s"] == 540 and m["wall"] < 600
    assert all(y["begin"] - x["end"] >= 30 for x, y in zip(sessions, sessions[1:]))
    a, c = read(key + "-64"), read(key)
    assert sessions[1]["interrupted"] and a["wall"] == sessions[1]["wall"] + sessions[2]["wall"]
    assert c["wall"] <= sessions[0]["wall"] + 0.05
    info = delivery(key, a, c)
    frames = {}
    meta = dict(pairs={str(i): row for i, row in zip(pair_ids, rows, strict=True)}, hashes={})
    for j in range(0, len(pair_ids), 4):
        with ZipFile(p / f"{tag}-{j // 4}.zip", "r" if verify else "w") as archive:
            for n in pair_ids[j : j + 4]:
                for i in (n, n + 1):
                    name = f"{i:03}.png"
                    if not verify:
                        archive.writestr(name, (root / name).read_bytes())
                    data = archive.read(name)
                    meta["hashes"][name] = hashlib.sha256(data).hexdigest()
                    frames[i] = np.asarray(Image.open(BytesIO(data)).convert("RGB"))
                    assert frames[i].shape == (1080, 1920, 3)
    if verify:
        assert meta == read(tag + "-references")
    else:
        (p / (tag + "-references.json")).write_text(json.dumps(meta) + "\n")
    prev = {}
    last = {}
    samples = []
    differences = []
    for i, pair in enumerate(
        zip(g.frames(p / (key + "-64.mp4")), g.frames(p / (key + ".mp4")), strict=True)
    ):
        lum = [g.assess6.luma(a.astype("f")) for a in pair]
        if i:
            a, b = [x - y for x, y in zip(lum, last, strict=True)]
            differences.append(
                dict(
                    frame=i,
                    base=g.avg(abs(a)),
                    new=g.avg(abs(b)),
                    delta=g.avg(abs(b - a)),
                    roi_delta=g.avg(abs((b - a)[g.box])),
                )
            )
        last = lum
        if i not in frames:
            continue
        target = g.assess6.luma(frames[i].astype("f"))
        for label, img, y in zip(("base", "new"), pair, lum, strict=True):
            m = g.assess6.metrics(img, frames[i], key)[0]
            err = y - target
            samples.append(
                dict(
                    method=label,
                    frame=i,
                    group=g.labels[i],
                    psnr=m["psnr"],
                    ssim=m["ssim"],
                    roi=g.avg(abs(err[g.box])),
                    tmae=g.avg(abs(err - prev[label])) if i - 1 in pair_ids else "",
                )
            )
            prev[label] = err
    assert len(samples) == 2 * len(frames) and len(differences) == 239
    summary = []
    for label in ("base", "new"):
        subset = [s for s in samples if s["method"] == label]
        summary.append(
            dict(
                method=label,
                n=len(subset),
                **{f: mean(s[f] for s in subset if s[f] != "") for f in ("psnr", "ssim", "roi", "tmae")},
            )
        )
    info.update(
        accepted="ungraded",
        reference_count=len(frames),
        worst=max(differences, key=lambda t: t["delta"])["frame"],
    )
    for suffix, table in [
        ("frames", samples),
        ("movement", differences),
        ("summary", summary),
        ("result", [info]),
    ]:
        g.store(tag + "-" + suffix + ".csv", table, verify)
    print(info, summary, flush=True)


if __name__ == "__main__":
    tables("--verify" in sys.argv)
