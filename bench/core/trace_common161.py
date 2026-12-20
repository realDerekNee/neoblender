"""Reassemble the archived linear controls inside the FIFO, never render in the scorer."""

import sys
from pathlib import Path

import metal_batch as mb
import numpy as np
import product_metal as pm
from product_linear import load
from trace_breakdown import dump


def reconstruct(root, dest, scene):
    mb.locked()
    sys.path.insert(0, str(Path("target/exr-reader").resolve()))
    import OpenEXR

    base = root.parent / "round1/eq6"
    archive = load(base / "results.json")[scene]["ref"]
    assert (
        archive["spp"] == 8192
        and archive["chunks"] == 8
        and archive["device"] == "METAL"
        and not archive["adaptive"]
        and archive["denoiser"] == "NONE"
        and (archive["w"], archive["h"]) == (1280, 720)
    )
    paths = [
        base / "ref_chunks" / scene / f"chunk_{i:06}_1024.exr"
        for i in range(0, 8192, 1024)
    ]
    record = {
        "files": {p.name: pm.digest(p) for p in paths},
        "blend": pm.digest(base / "blend" / f"{scene}.blend"),
        "archive": archive,
    }
    half = np.zeros((2, 720, 1280, 3), dtype="<f8")
    for i, p in enumerate(paths):
        with OpenEXR.File(str(p)) as im:
            rgb = im.channels()["RGBA"].pixels[:, :, :3]
            assert rgb.dtype == np.float32 and np.isfinite(rgb).all()
            half[i % 2] += rgb * 0.25
    out = dest / "common.npy"
    with out.open("xb") as f:
        np.save(f, half.mean(axis=0))
    record["linear"] = pm.digest(out)
    record["split_pct"] = float(
        100 * np.sqrt(((half[0] - half[1]) ** 2).mean() / (half[1] ** 2).mean())
    )
    if scene == "phone_dark":
        check = load(root.parent / "integrated/r13/archive/phone_dark/check.json")
        assert all(check[k] == record[k] for k in ("files", "blend", "linear"))
    dump(dest / "common.json", record)
    mb.locked()


def pool(dest, name, files, shape):
    """Sign raw references and average once in the same FIFO as the trials."""
    mb.locked()
    import hashlib

    path = dest / f"{name}.npy"
    receipt = dest / f"{name}.json"
    data = {p.name: pm.digest(p) for p in files}
    assert len(set(data.values())) == len(files)
    if receipt.exists():
        assert load(receipt) == {"inputs": data, "sha": pm.digest(path)}
        return
    result = np.zeros(shape, dtype="<f8")
    for p in files:
        a = np.fromfile(p, dtype="<f4").reshape(shape)
        assert np.isfinite(a).all()
        assert hashlib.sha256(a).hexdigest() == data[p.name]
        result += a
    with path.open("xb") as f:
        np.save(f, result / len(files))
    dump(receipt, {"inputs": data, "sha": pm.digest(path)})
    mb.locked()
