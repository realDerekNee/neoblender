"""Do not compare an unclamped glass frame with an old product-transport film."""

import json
import os
import sys
import time
from pathlib import Path

from trace_port161 import dump, load, mb, pm

SCRIPT = Path(__file__).with_name("trace_ref_capture168.py").resolve()


def plan(root):
    src = root / "round128/cycles"
    p = load(src / "plan.json")
    allc = load(src / "actual.json")
    key = "perfume_glass_1877"
    control = allc[key]
    row = p["cases"][key]
    h = pm.digest(Path(row["blend"]))
    assert row["blend_sha256"] == h == load(root / "round162/common.json")["blend"]
    assert control["settings"] == p["cycles"] | {"samples": 128, "seed": 1877}
    assert all(
        v["settings"] == p["cycles"] | {"samples": 128, "seed": p["cases"][k]["seed"]}
        for k, v in allc.items()
    )
    settings = p["cycles"] | {
        "samples": 8192,
        "seed": 61463,
        "use_denoising": False,
        "use_adaptive_sampling": False,
    }
    assert settings["sample_clamp_indirect"] == settings["blur_glossy"] == 0
    assert settings["glossy_bounces"] == 12
    return {
        "settings": settings,
        "chunk": 128,
        "blend": row["blend"],
        "sha": h,
        "w": row["w"],
        "h": row["h"],
        "view": control["view"],
        "version": control["version"],
        "lens": control["lens"],
        "script": pm.digest(SCRIPT),
    }


def fill(root, t, until):
    from trace_projects163 import monitored

    d = root / "round162"
    f = d / "strict"
    mb.locked()
    if f.exists() or until - time.monotonic() < 74:
        return
    p = plan(root)
    assert p == load(d / "strict-plan.json")
    command = p | {"owner": os.getppid(), "end": until - 5, "out": str(f)}
    result = monitored(
        f,
        [
            mb.BLENDER,
            "-b",
            "--factory-startup",
            "-Y",
            "-t",
            "4",
            "--python-exit-code",
            "1",
            "-P",
            SCRIPT,
            "--",
            json.dumps(command),
        ],
        {},
        until,
    )
    assert result["effective"] == p["settings"]
    assert (
        result["samples"] % 256 == 0 and len(result["rows"]) * 128 == result["samples"]
    )
    assert all(
        v["offset"] == 128 * i and v["length"] == 128
        for i, v in enumerate(result["rows"])
    )
    if result["samples"]:
        assert pm.digest(f / "strict.npy") == result["linear"]
    dump(f / "owner.json", {"from": str(t), "holder": os.getppid()})
    mb.locked()


def covered(root):
    """A full-frame score may only be requested after release and all 64 blocks."""
    base = root / "round162/strict"
    if not (base / "owner.json").is_file():
        return False
    own = load(base / "owner.json")
    if not (Path(own["from"]) / "lease.json").is_file():
        return False
    return load(base / "result.json")["samples"] == 8192


def signed(root, diagnostics=False):
    """Use only a complete optically matching film for admission."""
    from trace_score161 import q

    d = root / "round162"
    meta = load(d / "strict-plan.json")
    info = load(d / "strict/result.json")
    own = load(d / "strict/owner.json")
    receipt = load(Path(own["from"]) / "lease.json")
    assert 0 < receipt["seconds"] < 600 and receipt["holder"] == own["holder"]
    assert meta == plan(root)
    assert info["effective"] == meta["settings"]
    assert 0 < (d / "strict/result.json").stat().st_mtime_ns <= receipt["end_ns"]
    settings = info["effective"]
    assert (
        settings["sample_clamp_indirect"],
        settings["blur_glossy"],
        settings["glossy_bounces"],
    ) == (0, 0, 12)
    assert meta["sha"] == load(d / "common.json")["blend"]
    assert info["samples"] == 8192 or (diagnostics and info["samples"] > 0)
    assert info["samples"] == len(info["rows"]) * 128 and info["samples"] % 256 == 0
    assert all(
        r["offset"] == i * 128 and r["length"] == 128
        for i, r in enumerate(info["rows"])
    )
    assert len({r["sha"] for r in info["rows"]}) == len(info["rows"])
    assert all(r["mean"] > 0 for r in info["rows"])
    dst = d / "strict/strict.npy"
    assert pm.digest(dst) == info["linear"]
    data = q.load(dst, (720, 1280, 3))
    assert abs(data.mean() - info["mean"]) < 1e-7
    return data


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round162"
    p = plan(root)
    if sys.argv[2] == "prepare":
        if not (d / "strict-plan.json").exists():
            dump(d / "strict-plan.json", p)
        assert load(d / "strict-plan.json") == p
    elif sys.argv[2] == "run":
        assert not (d / "strict").exists()
        mb.quiet.MAX_JOB_SECONDS = 338
        f = d / "extra"
        f.mkdir()
        mb.batch(f, str(root), "worker")
    elif sys.argv[2] == "worker":
        end = time.monotonic() + 317
        fill(root, d / "extra", end)
