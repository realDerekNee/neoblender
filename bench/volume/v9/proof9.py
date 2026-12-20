"""Create disclosure tables and comparison plates after the timed campaigns."""

import hashlib, shutil, csv, json
from pathlib import Path
import numpy as np
import sys
from build import stamp
from run9 import base, base8
from gate9 import order
from review9 import gather, dump, load
import locations9, plates9, shift9, paired9, spots9


def csvdata(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def budgets(proof):
    data = csvdata(proof / "frames.csv")
    result = []
    for scene in ("perfume", "phone", "stage"):
        for tag in dict.fromkeys(
            r["tag"] for r in data if r["scene"] == scene and r["engine"] == "NeoBlender"
        ):
            subset = [
                r for r in data if r["scene"] == scene and r["tag"] == tag and r["engine"] == "NeoBlender"
            ]
            if len(subset) != 13:
                continue
            for r in subset:
                n = 1920 * 1080
                counts = [int(r[k]) for k in ("receiver_pixels", "mid_pixels", "top_pixels")]
                counts = [n - sum(counts), *counts]
                samples = [int(r[k] or 0) for k in ("minimum", "receiver", "middle", "max_spp")]
                rays = [x * y for x, y in zip(counts, samples)]
                assert min(counts) >= 0 and abs(sum(rays) / n - float(r["effective"])) < 1e-3
                for name, c, s, count in zip(("base", "receiver", "edge", "max"), counts, samples, rays):
                    if c:
                        result.append(
                            dict(
                                scene=scene,
                                tag=tag,
                                frame=r["frame"],
                                level=name,
                                spp=s,
                                pixels=c,
                                pixel_share=c / n,
                                primary_samples=count,
                                sample_share=count / sum(rays),
                            )
                        )
    dump(proof / "budget.csv", result)


def measured_runs(proof, release):
    current = (base / release / "source").read_text().strip()
    assert current == stamp()
    records = []
    for f in sorted(base.glob("*/study/*/cost.jsonl")):
        tag = f.parents[2]
        for j in load(f):
            records.append(
                dict(group=tag.name, scene=f.parent.name, source=(tag / "source").read_text().strip(), **j)
            )
    with (proof / "native.jsonl").open("w") as fp:
        for r in records:
            print(json.dumps(r), file=fp)
    shutil.copyfile(base / "ladder/raw.jsonl", proof / "cycles.jsonl")
    with (proof / "regions.jsonl").open("w") as fp:
        for f in sorted(base.glob("*-*-*/raw.jsonl")):
            if f.parent.name.startswith(("roi", "soft", "cy-")):
                for r in load(f):
                    assert not r.get("replay")
                    print(json.dumps(dict(group=f.parent.name, **r)), file=fp)
    for path in ["normal-tests.log", "metal-tests.log"]:
        assert "test result: ok." in (base / release / path).read_text()
        shutil.copyfile(base / release / path, proof / path)
    shutil.copyfile(base8 / "saved.json", proof / "saved.json")
    for file in ["paired.csv", "fresh.csv", "cadence.csv", "alloc64.csv", "slots.log"]:
        shutil.copyfile(base / file, proof / file)
    tests = []
    for f in sorted(base.glob("*/sweep-*/sweep.csv")):
        tests.extend(
            dict(build=f.parents[1].name, pilot=f.parent.name.split("-")[-1], **r) for r in csvdata(f)
        )
    dump(proof / "diagnostics.csv", tests)
    manifest = {
        "source": current,
        "binary": sha(base / release / "volume_frames"),
        "frames": order,
        "compared": "Cycles 1024 A and B, original 2048 glints",
        "threshold": 74 / 139,
    }
    (proof / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")


def sanity(proof, selected):
    rows = csvdata(proof / "frames.csv")
    verified = []
    for scene, z in selected.items():
        for who in ("cycles", "neo"):
            full = [r for r in rows if r["scene"] == scene and r["tag"] == z[who]]
            by_frame = {int(r["frame"]): r for r in full}
            assert set(by_frame) == set(order) and len(full) == 13
            assert all(r["numeric"] == "True" for r in full)
            assert abs(sum(float(r["seconds"]) for r in full) - float(z[who + "_s"])) < 1.0e-5
            for i, r in by_frame.items():
                p = Path(r["path"])
                verified.append(
                    dict(
                        scene=scene,
                        frame=i,
                        engine=who,
                        tag=z[who],
                        seconds=r["seconds"],
                        path=r["path"],
                        sha256=sha(p),
                        reference=sha(plates9.hero(scene, i)),
                        margin_psnr=r["margin_psnr"],
                        margin_ssim=r["margin_ssim"],
                        margin_detail=r["margin_detail"],
                    )
                )
        assert abs(float(z["ratio"]) - float(z["cycles_s"]) / float(z["neo_s"])) < 1.0e-7
    dump(proof / "accepted.csv", verified)
    assert len(verified) == 26 * len(selected)


def run(out, release, available=False):
    proof = out / "proof"
    proof.mkdir(parents=True, exist_ok=True)
    gather(proof, release)
    budgets(proof)
    paired9.paired()
    measured_runs(proof, release)
    selected = {r["scene"]: r for r in csvdata(proof / "ratios.csv")}
    if not available:
        assert set(selected) == {"phone", "stage", "perfume"}
    sanity(proof, selected)
    if available:
        print("Snapshot only. Full comparisons available for", sorted(selected))
        return
    nb, cy = [selected["perfume"][k] for k in ("neo", "cycles")]
    locations9.inspect(proof, nb, cy)
    shift9.align_residuals(proof, nb, cy)
    phone, stage = [selected[n]["neo"] for n in ("phone", "stage")]
    phone_cap, stage_cap = [int(selected[n]["cycles"].split("-")[1]) for n in ("phone", "stage")]
    plates9.run(out, nb, cy, phone, stage, phone_cap, stage_cap)
    spots9.chart(out / "positions.png", nb, cy)
    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    for n, i in [("perfume", 31), ("phone", 16), ("stage", 60)]:
        for r in csvdata(proof / "accepted.csv"):
            if r["scene"] == n and int(r["frame"]) == i:
                dest = frames / f"{n}-{i}-{r['engine']}.png"
                shutil.copyfile(r["path"], dest)
                assert sha(dest) == r["sha256"]
        shutil.copyfile(plates9.hero(n, i), frames / f"{n}-{i}-2048.png")


if __name__ == "__main__":
    assert __debug__ and sys.argv[3:] in ([], ["--available"])
    run(Path(sys.argv[1]), sys.argv[2], bool(sys.argv[3:]))
