"""Cache immutable evaluated streams for reopening pinned, packed demos.

A miss always requires a full export. Never cache lighting estimates, images
from the tracer or compositor, or edits made in a running Blender session.
The toolchain fingerprint, source digest and external dependency list must
come from that export. Reopen verifies *all* stream bytes in parallel.
"""

import ctypes as ct
import hashlib
import mmap
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def digest(path):
    # Some Blender builds ship the software-only hashlib. Map one file per
    # worker and use the same SHA-256 with the system implementation. The
    # one-shot CommonCrypto interface has a 32-bit length.
    with path.open("rb") as f:
        length = os.fstat(f.fileno()).st_size
        if sys.platform == "darwin" and 0 < length < 2**32:
            from export_cache import _sha256

            if _sha256:
                result = ct.create_string_buffer(32)
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
                    ptr = ct.addressof(ct.c_char.from_buffer(mapped))
                    if _sha256(ct.cast(ptr, ct.c_char_p), length, result):
                        return result.raw.hex()
        return hashlib.file_digest(f, "sha256").hexdigest()


def producer(blender):
    folder = Path(__file__).resolve().parent
    sources = [
        folder / name
        for name in (
            "instanced.py",
            "atlas_surface.py",
            "export_cache.py",
            "strand_cache.py",
            "material_pool.py",
            "render_tangent.py",
            "snapshot_cache.py",
            "restart.py",
            "program_hint.py",
            "cold_blender.py",
        )
    ]
    first = folder.parent / "first_frame"
    sources.extend(
        first / name for name in ("bulk_mesh.py", "bulk_mesh.c", "material_ids.py")
    )
    native = first.parents[1] / "target/release/libnbmesh.dylib"
    if native.is_file():
        sources.append(native)
    sources.extend(sorted((folder.parent / "production").glob("*.py")))
    # Include the executable as well as the exporter sources. No stale
    # assumption about the meaning of the application's version string.
    return [digest(Path(blender)), *map(digest, sources)]


def inventory(folder):
    files = [
        folder / name
        for name in (
            "native.json",
            "images.json",
            "controls.json",
            "points.bin",
            "corners.bin",
            "arcs.bin",
            "channels.bin",
            "roots.bin",
            "instances.bin",
        )
    ]
    files += sorted(folder.glob("*.rgba"))
    if (folder / "delta.json").exists() or any(
        p.is_symlink() or not p.is_file() for p in files
    ):
        raise ValueError("incomplete or edited stream set")
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip((f.name for f in files), pool.map(digest, files), strict=True))


def dependencies(paths):
    found = {}
    for name in sorted(set(paths)):
        p = Path(name)
        if (
            not p.is_absolute()
            or p.is_dir()
            or any(c in name for c in ("#", "<", ">", "*"))
        ):
            raise ValueError("unresolved dependency")
        found[name] = digest(p) if p.is_file() else None
    return found


def seal(folder, source, fingerprint, paths):
    return {
        "source": source,
        "producer": fingerprint,
        "dependencies": dependencies(paths),
        "streams": inventory(folder),
    }


def reopen(base, dest, record, source, fingerprint):
    proof = record.get("sealed")
    if (
        not proof
        or proof["source"] != source
        or proof["producer"] != fingerprint
        or record["sha256"] != source
        or record["args"]["action"] != "capture"
        or record["args"].get("edits")
        or record["args"]["source"] != "capture"
        or proof["dependencies"] != dependencies(proof["dependencies"])
    ):
        return False
    if inventory(base) != proof["streams"]:
        return False
    # Create a separate namespace for the new film and logs. Linked inputs
    # are treated as immutable by the renderer and the capture tool.
    for name in proof["streams"]:
        os.link(base / name, dest / name)
    return True
