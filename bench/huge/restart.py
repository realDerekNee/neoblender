"""Restart a pinned project using only verified evaluated scene inputs.

The exporter and compositor still open the original .blend. No images from
either renderer, program predictions or BVHs are stored here.
"""

import json
import os
import time
from pathlib import Path

import snapshot_cache as cache


def settings(job):
    # Samples, seed and Metal programs are deliberately independent.
    return {k: job[k] for k in ("scene", "blend", "height", "bulk_mesh")}


def seal(path, job, source, blender, external):
    if not job["staged"] or job.get("reuse_from") or external is None:
        raise ValueError("need a complete first export with dependency inventory")
    start = time.perf_counter()
    if cache.digest(Path(job["blend"])) != source:
        raise ValueError("project changed during export")
    proof = cache.seal(path, source, cache.producer(blender), external)
    proof["settings"] = settings(job)
    with (path / "evaluated.json").open("x") as f:
        json.dump(proof, f)
    return (time.perf_counter() - start) * 1000


def restore(job, path, blender, external, frame, size):
    """A stale cache falls through to the normal staged capture, on the same clock."""
    base = Path(job["reuse_from"])
    if not job["staged"] or job.get("workers") or job.get("edits") or job.get("base"):
        raise ValueError("restart requires an unedited staged project")
    start = time.perf_counter()
    try:
        proof = json.loads((base / "evaluated.json").read_text())
        if (
            proof["settings"] != settings(job)
            or proof["source"] != cache.digest(Path(job["blend"]))
            or proof["producer"] != cache.producer(blender)
            or proof["dependencies"] != cache.dependencies(external)
            or cache.inventory(base) != proof["streams"]
        ):
            return None
        scene = json.loads((base / "native.json").read_text())
        if scene["frame"] != frame or (scene["width"], scene["height"]) != size:
            return None
        if scene.get("border") or "stats" not in scene:
            return None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    # Only locally enumerated files may enter the new namespace. Never
    # render against a mix of newly evaluated and previously sealed files.
    linked = []
    try:
        for name in proof["streams"]:
            dest = path / name
            os.link(base / name, dest)
            linked.append(dest)
    except OSError:
        for dest in linked:
            dest.unlink()
        return None
    return {
        "stats": scene["stats"],
        "notes": scene.get("notes", []),
        "streams": len(linked),
        "textures": sum(p.name.startswith("node") for p in linked),
        "bytes": sum(p.stat().st_size for p in linked),
        "verify_ms": 1000 * (time.perf_counter() - start),
        "source": proof["source"],
    }


def require_restart(record):
    job, capture = record["job"], record["capture"]
    info = capture.get("restored")
    if (
        not job.get("reuse_from")
        or not job["staged"]
        or not info
        or info["source"] != record["sha256"]
        or not 0 < info["verify_ms"] <= capture["layout_ms"]
        or not 0 <= info["textures"] < info["streams"]
        or info["textures"] != capture["atlas"]["hits"]
        or info["bytes"] <= 0
        or info["stats"] != capture["stats"]
    ):
        raise ValueError("incomplete evaluated-stream restart")
