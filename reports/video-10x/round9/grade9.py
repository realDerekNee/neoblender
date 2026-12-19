"""Score decoded continuous streams, independent of shot generation. Recompute on a clean checkout."""

from pathlib import Path
import sys
import subprocess as sp
from statistics import mean
import json
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from PIL import Image

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r9"
sys.path.insert(0, str(p.parent / "round8"))
from gate8 import assess6, save, table  # noqa: E402
from ship import labels, ids, pairs, avg, decode  # noqa: E402
from deliver8 import digest, validate  # noqa: E402

cases = ("pavilion", "washer", "traffic")
box = np.s_[270:810, 480:1440]


def read(name):
    return json.loads((p / name).read_text())


def frames(path):
    # The rejected shot must remain readable even with duplicate source frames.
    if not path.name.startswith("pavilion"):
        yield from decode(path)
        return
    data = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_frames,codec_name,pix_fmt:frame=key_frame",
                "-of",
                "json",
                path,
            ]
        )
    )
    (stream,) = data["streams"]
    assert tuple(
        stream[k] for k in ("width", "height", "r_frame_rate", "nb_frames", "codec_name", "pix_fmt")
    ) == (1920, 1080, "24/1", "240", "h264", "yuv420p")
    assert [n for n, x in enumerate(data["frames"]) if x["key_frame"]] == list(range(0, 240, 20))
    with sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            path,
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=sp.PIPE,
    ) as proc:
        for _ in range(240):
            yield np.frombuffer(proc.stdout.read(1080 * 1920 * 3), "u1").reshape(1080, 1920, 3)
        assert not proc.stdout.read(1)
    assert proc.returncode == 0


def store(file, rows, verify):
    file = p / file
    if verify:
        for a, b in zip(rows, table(file), strict=True):
            for k, v in a.items():
                assert str(v) == b[k] or abs(float(v) - float(b[k])) < 1e-6, (file, k, v, b[k])
    else:
        save(file, rows)


def references(key, verify):
    output = {}
    info = []
    # Keep each binary below 40 MiB even for a noisy frame.
    for j in range(0, len(ids), 5):
        name = p / f"{key}-truth-{j // 5}.zip"
        with ZipFile(name, "r" if verify else "w") as archive:
            for i in ids[j : j + 5]:
                file = f"{i:03}.png"
                if not verify:
                    raw = (r / f"{key}-ref256" / file).read_bytes()
                    archive.writestr(file, raw)
                buf = archive.read(file)
                output[i] = np.asarray(Image.open(BytesIO(buf)).convert("RGB"))
                assert output[i].shape == (1080, 1920, 3)
                info.append(dict(frame=i, sha256=sha256(buf).hexdigest()))
    store(key + "-references.csv", info, verify)
    return output


def audit(key):
    base = read(key + "-64.json")
    test = read(key + "-video.json")
    freeze = read("freeze.json")
    assert freeze["binary"] == test["program"]
    for k, f in (("inputs", "inputs.json"), ("plan", "PLAN.md"), ("driver", "run9.py")):
        assert freeze[k] == digest(p / f)
    assert base["sha256"] == digest(p / (key + "-64.mp4")) and test["sha256"] == digest(p / (key + ".mp4"))
    assert (
        base["mode"] == "fine"
        and base["spp"] == 64
        and base["chunk_size"] == 20
        and len(base["chunks"]) == 12
    )
    jobs = list(map(json.loads, (p / f"{key}-stock.jsonl").read_text().splitlines()))
    assert {
        x["start"]
        for x in jobs
        if x["mode"] == "ref" and x["spp"] == 256 and not x["errors"] and not x["code"] and x["count"] == 2
    } == set(ids[::2])
    success = [x for x in jobs if x["key"] in base["chunks"]]
    assert [x["start"] for x in success] == list(range(0, 240, 20))
    assert all(
        x["mode"] == "fine" and x["spp"] == 64 and not x["code"] and not x["errors"] for x in success
    )
    assert abs(sum(x["process_s"] for x in success) + base["join_s"] - base["process_s"]) < 1e-6
    assert base["wall"] >= base["process_s"]
    assert len(test["parts"]) == 12 and [x["start"] for x in test["parts"]] == list(range(0, 240, 20))
    chunks = []
    attempts = test["attempts"]
    for j, a in enumerate(attempts):
        assert a["first"] == len(chunks) and a["index"] == j
        assert bool(a["code"]) == (j < len(attempts) - 1)
        chunks.extend([[f"attempt-{j}.rgba", i] for i in range(a["frames"])])
        if a["selection"]:
            (s,) = a["selection"]
            assert len(s["counts"]) == 3 and all(sum(x) == 14400 for x in s["counts"])
            sharp = sum(x[3] for x in s["counts"]) / 43200
            gloss = sharp + sum(x[2] for x in s["counts"]) / 43200
            tier = (
                "moving"
                if s["motion"]
                else "10,even128"
                if sharp >= 0.05
                else "10,sail"
                if gloss >= 0.08
                else "matte"
            )
            assert s["tier"] == test["variant"] == tier
    assert len(chunks) == 240 and chunks == [q for b in test["parts"] for q in b["inputs"]]
    assert sum(x["wall"] for x in attempts) <= test["trace_wall"] <= test["pre_encode"] <= test["wall"]
    assert sum(x["seconds"] for x in test["parts"]) + test["pre_encode"] <= test["wall"]
    if key == "pavilion":
        assert base["diagnostic"] and test["diagnostic"] and base["duplicates"]
    else:
        assert freeze["stock"] == base["program"] and not test.get("diagnostic")
    continuity = all([validate(p / (key + ext), 240) for ext in ("-64.mp4", ".mp4")])
    detail = attempts[-1]["stats"][0]
    if tier == "moving":
        assert detail["moved_tris"] > 0
    return dict(
        scene=key,
        tier=tier,
        gloss=gloss,
        sharp=sharp,
        base=base["process_s"],
        base_wall=base["wall"],
        wall=test["wall"],
        base_rejected=len(base["rejected"]) + len(base.get("aborted", [])),
        retries=len(attempts) - 1 + sum(len(a["recovered"]) for a in attempts),
        speed=base["process_s"] / test["wall"],
        both=base["wall"] / test["wall"],
        continuous=continuity and not test.get("diagnostic", False),
        trace=test["trace_wall"],
        repair_fraction=detail.get("patch_pixels", 0) / (240 * 1920 * 1080),
        area_ms=detail.get("patch_ms", 0),
    )


def score(key, verify=False):
    info = audit(key)
    truth = references(key, verify)
    samples = []
    timeline = []
    prev = {}
    old = []
    prior = None
    for i, images in enumerate(zip(frames(p / (key + "-64.mp4")), frames(p / (key + ".mp4")), strict=True)):
        a, b = images
        y = [assess6.luma(frame.astype("f")) for frame in images]
        if i:
            d0, d1 = [x - v for x, v in zip(y, old, strict=True)]
            diff = d1 - d0
            timeline.append(
                dict(
                    frame=i,
                    base=avg(abs(d0)),
                    new=avg(abs(d1)),
                    delta=avg(abs(diff)),
                    roi_delta=avg(abs(diff[box])),
                    mae=avg(abs(y[1] - y[0])),
                    exact_base_repeat=bool(np.array_equal(a, prior[0])),
                    exact_new_repeat=bool(np.array_equal(b, prior[1])),
                )
            )
        old = y
        prior = images
        if i not in truth:
            continue
        target = assess6.luma(truth[i].astype("f"))
        for method, pixels, v in zip(("base", "new"), images, y, strict=True):
            errors = v - target
            m = assess6.metrics(pixels, truth[i], key)[0]
            second = i - 1 in pairs[labels[i]]
            changes = errors - prev[method] if second else None
            samples.append(
                dict(
                    method=method,
                    frame=i,
                    group=labels[i],
                    psnr=m["psnr"],
                    ssim=m["ssim"],
                    mae=m["mae"],
                    roi=avg(abs(errors[box])),
                    tmae=avg(abs(changes)) if second else "",
                    roi_t=avg(abs(changes[box])) if second else "",
                )
            )
            prev[method] = errors
    assert len(samples) == 40 and len(timeline) == 239
    store(key + "-frames.csv", samples, verify)
    store(key + "-movement.csv", timeline, verify)
    summary = []
    for g in ("main", "extra", "gate"):
        for method in ("base", "new"):
            rows = [
                q
                for q in samples
                if q["method"] == method
                and (q["frame"] in (16, 103, 229) if g == "gate" else q["group"] == g)
            ]
            fields = ["psnr", "ssim", "mae", "roi"] + ([] if g == "gate" else ["tmae", "roi_t"])
            m = {k: mean(x[k] for x in rows if x[k] != "") for k in fields}
            if method == "base":
                base = m
            ok = (
                m["roi"] <= base["roi"]
                if g == "gate"
                else (
                    m["psnr"] >= base["psnr"] - 0.30
                    and m["ssim"] >= base["ssim"] - 0.003
                    and m["tmae"] <= 1.1 * base["tmae"]
                )
            )
            summary.append(dict(group=g, method=method, passed=ok, **m))
            if method == "new":
                info[g] = ok
    store(key + "-quality.csv", summary, verify)
    info["accepted"] = all(info[k] for k in ("main", "extra", "gate", "continuous"))
    info["ten_x"] = info["accepted"] and info["speed"] >= 10
    info["worst"] = max(timeline, key=lambda x: x["delta"])["frame"]
    store(key + "-result.csv", [info], verify)
    print(key, info["speed"], info["accepted"], info["worst"], flush=True)


if __name__ == "__main__":
    verify = "--verify" in sys.argv
    keys = [k for k in sys.argv[1:] if k in cases] or cases
    for key in keys:
        score(key, verify)
