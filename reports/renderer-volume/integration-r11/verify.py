"""Offline verification of the paired Studio measurements. No Blender or network."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent).resolve()
PROOF = D / "proof"
BUILDS = ("base", "edge", "shaft")
SCENES = {
    "phone", "stage", "perfume", "phone_dark", "perfume_glass", "speaker_light",
    "water", "classroom", "monster", "spring", "junk",
}


def read(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def image(p, digest):
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(f"wrong image digest: {p}")
    with Image.open(p) as im:
        return np.array(im.convert("RGB"), dtype=np.int16)


def references():
    groups = defaultdict(list)
    for item in read(PROOF/"reference-segments.csv"):
        groups[item["reference"]].append(item)
    assert len(groups) == 6 and sum(map(len,groups.values())) == 28
    for name, rows in groups.items():
        path = D/"references"/name
        header = json.loads((PROOF / (name+"-reference.json")).read_text())
        image_path = path / "linear.npy"
        assert hashlib.sha256(image_path.read_bytes()).hexdigest() == header["linear"]
        rgb = np.load(image_path, mmap_mode="r", allow_pickle=False)
        receipt = header["row"]
        assert rgb.shape == (receipt["h"], receipt["w"], 3)
        assert np.isfinite(rgb).all()
        assert math.isclose(float(rgb.mean(dtype=np.float64)), np.mean(receipt["chunk_means"]), rel_tol=4e-6)
        start = 0
        for i,row in enumerate(rows):
            assert float(row["mean"]) == receipt["chunk_means"][i]
            assert int(row["offset"]) == start
            start += int(row["count"])
            with (path / row["frame"]).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"]
        assert start == receipt["spp"]
    print("6 local references / 28 non-overlapping subsets verified")


def check():
    if not __debug__:
        raise ValueError("enable Python assertions")
    batches = defaultdict(dict)
    for row in read(D / "frames.csv"):
        b = row["build"]
        rows = batches[row["trial"]]
        assert b in BUILDS and b not in rows
        rows[b] = row
    initial = {"rawPhone","rawStage","rawPerfume","studioPhone","studioPerfumeC","studioSpeaker",
               "classroomC","monsterC","glassWater","springB","junkC","activePhone","activeStageB",
               "activePerfume","repeatPhoneC","repeatStage","repeatPerfume",
               "capPhone","capSpeaker","capPerfume","capWater"}
    native = {"nativePhone", "nativeSpeaker", "nativePerfume", "nativeWater"}
    assert set(batches) == initial | native | {"blindPhone", "blindAdaptive"}
    assert {rows["base"]["scene"] for rows in batches.values()} == SCENES
    tickets = defaultdict(list)
    for line in (PROOF / "leases.jsonl").read_text().splitlines():
        q = json.loads(line)
        tickets[q["group"]].append(q)
    receipts = json.loads((PROOF / "renders.json").read_text())
    assert set(receipts) == set(batches)
    faults = defaultdict(list)
    for tag, rows in batches.items():
        assert set(rows) == set(BUILDS)
        a = rows["base"]
        path = D / "images" / tag
        assert path.parent == D / "images"
        large = a["mode"] == "instanced"
        ticket = tickets[tag + ("-trace" if large else "")]
        assert ticket[0]["op"] == "grant" and ticket[-1]["op"] == "release"
        assert len({v["pid"] for v in ticket}) == 1
        children = ticket[1:-1]
        assert all(c["rc"] == 0 and c["op"] == "child" for c in children)
        joint = tag in native and tag != 'nativePhone'
        assert len(children) == (6 if large else 5 if joint else 3)
        assert "|".join(v["key"] for v in children) == a["order"]
        refs = [image(path / f"ref{i}.png", h) for i, h in enumerate(a["reference_sha"].split("|"))]
        if tag in native:
            assert a["mode"] == "native" and a["size"] == "1920x1080" and a["spp"] == "4096"
            assert a["reference_spp"] == "1024"
            receipt = json.loads((PROOF / (a["scene"]+"-native-reference.json")).read_text())
            assert receipt["source"] == a["blend_sha"] and receipt["png"] == a["reference_sha"]
            ref = receipt["row"]
            assert ref["spp"] == 1024 and ref["chunks"] == 4
            assert ref["denoiser"] == "NONE" and not ref["adaptive"]
            assert (ref["w"], ref["h"]) == (1920, 1080)
            assert len(set(ref["chunk_means"])) == 4
            if joint:
                assert [c["key"] for c in children[:2]] == [a["scene"]+"-rna", a["scene"]+"-reference"]
            else:
                t = tickets["native-full-"+a["scene"]]
                assert [x["op"] for x in t] == ["grant", "child", "child", "release"]
                assert t[1]["rc"] == t[2]["rc"] == 0 and t[-1]["time"] < ticket[0]["time"]
            settings = receipts[tag]["base"]["input"]["env"]
            control = json.loads(settings["NB_BENCH_CYCLES"])
            assert all(control[k] == v for k, v in ref["transport"]["source"].items())
            assert settings["DENOISE"] and abs(settings["NB_ADAPTIVE"] - 0.01) < 1e-8
        orig = image(path / "base.png", a["png_sha"])
        assert len(refs) == (2 if large else 1)
        assert orig.shape == tuple(map(int, reversed(a["size"].split("x")))) + (3,)
        for b in BUILDS:
            r = rows[b]
            for k in ("scene", "frame", "mode", "size", "spp", "seed", "blend_sha",
                      "reference_sha", "reference_spp", "order"):
                assert r[k] == a[k]
            rec = receipts[tag][b]
            assert rec["version"] == r["version"]
            assert rec["input"] == receipts[tag]["base"]["input"]
            assert len(rec["binary"]) == 64
            if large:
                assert rec["binary"] == receipts[tag]["base"]["binary"]
            assert rec["first_ms"] == float(r["first_ms"])
            assert rec["warm_ms"] / 1000 == float(r["seconds"]) > 0
            assert abs(rec["trace_ms"] - float(r["trace_ms"])) < 1e-9
            assert abs(rec["post_ms"] - float(r["post_ms"])) < 1e-9
            cur = orig if b == "base" else image(path / (b + ".png"), r["png_sha"])
            assert cur.shape == orig.shape and all(z.shape == cur.shape for z in refs)
            error = sum(int(np.sum((cur.astype(np.int32) - z)**2, dtype=np.int64)) for z in refs)
            assert error == int(r["sse"])
            assert cur.size * len(refs) == int(r["n_rgb"])
            assert math.sqrt(error / int(r["n_rgb"])) == float(r["rmse"])
            assert int(np.count_nonzero((cur != orig).any(2))) == int(r["changed_pixels"])
            assert int(np.abs(cur - orig).max()) == int(r["max_change"])
            ok = [float(r["seconds"]) <= float(a["seconds"]), error <= int(a["sse"])]
            assert list(map(str, ok)) == [r["speed_ok"], r["error_ok"]]
            if not all(ok):
                faults[b].append(tag)
    for b in BUILDS:
        assert "9 passed; 0 failed" in (PROOF / f"furnace-{b}.txt").read_text()
        suite = PROOF / f"physics-{b}"
        for profile in ("physics", "product"):
            for name, count in (("checks", 45), ("needle", 6)):
                results = [v for v in read(suite / (name + ".csv")) if v["run"] == profile]
                assert len(results) == count and all(v["passed"] == "True" for v in results)
            film = [v for v in read(suite / "cycles.csv") if v["profile"] == profile]
            assert len(film) == 9
            assert {v["case"] for v in film if v["spatial_passed"] == "False"} == {"port2", "port60"}
    for scene in ("spring", "junk"):
        z = [v for v in read(PROOF / "linear-large.csv") if v["scene"] == scene]
        assert len(z) == 3 and len({v["output_sha"] for v in z}) == 1
        assert all(v["output_sha"] == v["receipt_sha"] for v in z)
    assert all(v["same"] == "True" and v["ff7e308"] == v["895895f"]
               for v in read(PROOF / "r9-functions.csv"))
    references()
    print(f"{len(batches)} tickets / {3 * len(batches)} outputs verified")
    for b in BUILDS[1:]:
        print(b, "FAIL" if faults[b] else "check visual review", ", ".join(faults[b]))


if __name__ == "__main__":
    check()
