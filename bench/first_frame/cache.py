"""Read-only reuse of an evaluated input on a trusted local filesystem.

No result, guidance, accumulation or timing is a cache input. A generation
is usable only while its sources and all raw assets are unchanged.
"""

import json
import os
from pathlib import Path
import tempfile


def stamp(path, missing_ok=False):
    try:
        s = path.stat()
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    return [str(path.resolve()), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def inputs(src, binary):
    here = Path(__file__).resolve().parent
    production = here.parent / "production"
    files = [src, Path(binary), here / "cache.py", here / "edit.py", here / "run.py", here / "chart_stream.py",
             here / "parallel_geometry.py", here / "pool.py", here / "blender_host.py",
             here.parents[1] / "interop/web/portal.py"]
    files += [production / f for f in ("capture.py", "materials.py", "config.py")]
    # A native converter change must invalidate even a disk hit. Its
    # presence is optional on the portable foreach_get path.
    files.extend((here / "bulk_mesh.py", here / "bulk_mesh.c"))
    lib = here.parents[1] / "target/release/libnbmesh.dylib"
    return [stamp(p) for p in files] + [stamp(lib, missing_ok=True)]


def contents(folder, side, count):
    names = ["dependencies.json", "scene.json", "geometry.bin", "overlay.bin"]
    names += [f"tiles{i}.tga" for i in range((count + side * side - 1) // (side * side))]
    scene = json.loads((folder / "scene.json").read_text())
    if scene["curves"]:
        names.append("curves.bin")
    if scene["environment"].get("hdri_path"):
        names.append("world.hdr")
    if scene["environment"].get("camera_panorama"):
        names.append("camera.hdr")
    return {n: stamp(folder / n) for n in names}


def dependencies(folder):
    files = json.loads((folder / "dependencies.json").read_text())
    if any(not Path(x).is_absolute() or any(t in x for t in ("<UDIM>", "#", "<UVTILE>")) for x in files):
        raise ValueError("untracked dependencies")
    return {p: stamp(Path(p), True) for p in files}


def publish(folder, source, started, row):
    # A writer opens a new generation only after a successful full export.
    deps = dependencies(folder)
    if any(s and s[-1] > started for s in deps.values()):
        return False
    data = dict(source=source, height=row["height"], side=row["atlas_side"], count=row["tiles"],
                deps=deps, assets=contents(folder, row["atlas_side"], row["tiles"]))
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as tmp:
        json.dump(data, tmp)
    os.replace(tmp.name, folder / "inputs.json")
    return True


def generation(folder, source, height):
    """Validated metadata also identifies the exact resident GPU generation."""
    try:
        data = json.loads((folder / "inputs.json").read_text())
        if (data["source"] == source and height == data["height"] and data["side"] in (4, 6)
                and 0 <= data["count"] <= 16384 and data["deps"] == dependencies(folder)
                and data["assets"] == contents(folder, data["side"], data["count"])):
            return data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def restore(folder, source, height):
    data = generation(folder, source, height)
    return data["side"] if data else None
