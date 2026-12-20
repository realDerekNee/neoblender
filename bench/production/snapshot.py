"""Reuse only verified, camera-independent scene inputs and the saved camera.

Entries are small atomic manifests referencing the last capture directory.
Only the evaluated input (never beauty, radiance, guides or times) is copied.
Missing captures, modified dependencies, or damaged assets cause a rebuild.
"""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fast_gi(scene):
    """Only REPLACE shortens paths. ADD is not a replacement bounce limit."""
    cycles = scene.cycles
    enabled = scene.render.use_simplify and cycles.use_fast_gi
    method = cycles.fast_gi_method if enabled else "OFF"
    world = getattr(scene.world, "light_settings", None)
    # The evaluated world shader, including camera-only overrides, remains
    # the background. world.color alone is not its emitted radiance.
    return dict(
        fast_gi_method=method,
        ao_bounces=cycles.ao_bounces_render if method == "REPLACE" else 0,
        ao_distance=getattr(world, "distance", 0.0),
        ao_factor=getattr(world, "ao_factor", 1.0),
    )


def duplicate_interface(seen, key, material, block):
    """Avoid ping-pong at an exactly repeated, identically oriented glass boundary.

    The key includes ray visibility and per-instance variants. Compare every
    corner (world position, orientation, normal and UV), without a tolerance.
    Never coalesce opposite boundaries or a second pane across a thin gap.
    """
    if material.get("transmission") != 1 or material.get("alpha", 1) != 1:
        return False
    token = (key, hashlib.sha256(block).digest())
    if token in seen:
        return True
    seen.add(token)
    return False


def assets(path):
    scene = json.loads((path / "scene.json").read_text())
    count = scene["tiles"]
    if not isinstance(count, int) or not 0 <= count <= 16384:
        raise ValueError("invalid tile count")
    names = ["scene.json", "dependencies.json", "audit.json", "geometry.bin"]
    names.extend(f"map{i}.png" for i in range(count))
    if scene.get("corner_overlay"):
        names.append("overlay.bin")
    if scene["curves"]:
        names.append("curves.bin")
    if scene["environment"].get("hdri_path"):
        names.append("world.hdr")
    if scene["environment"].get("camera_panorama"):
        names.append("camera.hdr")
    return names


class Snapshot:
    def __init__(self, root, source, height, blender):
        self.root = root.resolve()
        self.source = source.resolve()
        self.blender = Path(blender)
        self.height = height
        self.version = self.signature()
        self.index = self.root / (".capture-" + self.version + ".json")

    def signature(self):
        here = Path(__file__).resolve().parent
        binary = self.blender.stat()
        version = [
            1,
            str(self.blender),
            binary.st_size,
            binary.st_mtime_ns,
            self.height,
            str(self.source),
            digest(self.source),
        ]
        for f in (
            "capture.py",
            "materials.py",
            "shadow_glass.py",
            "height_fields.py",
            "surface_maps.py",
            "config.py",
            "run.py",
            "snapshot.py",
            "../../interop/web/portal.py",
        ):
            version.append(digest(here / f))
        return hashlib.sha256(json.dumps(version).encode()).hexdigest()

    def deps(self, folder):
        paths = json.loads((folder / "dependencies.json").read_text())
        result = {}
        # Packed demos may reference the application's bundled brush libraries.
        resources = self.blender.resolve().parent.parent / "Resources"
        for raw in paths:
            p = Path(raw)
            if not p.is_absolute() or any(x in raw for x in ("<UDIM>", "#", "<UVTILE>")):
                raise ValueError("untracked dependency pattern")
            # Remember absence too, for example the missing IES file in Flat.
            if not p.exists():
                result[raw] = None
            elif p.resolve().is_relative_to(self.source.parent) or (
                self.blender.parent.name == "MacOS" and p.resolve().is_relative_to(resources)
            ):
                result[raw] = digest(p)
            else:
                raise ValueError("dependency outside the scene directory")
        return result

    def save(self, folder, stats):
        if self.signature() != self.version or folder.resolve().parent != self.root:
            return False
        try:
            deps = self.deps(folder)
        except (OSError, ValueError):
            return False
        info = dict(
            source=self.version,
            directory=folder.name,
            dependencies=deps,
            summary={k: stats[k] for k in ("triangles", "curves", "materials", "lights", "tiles")},
            assets={name: digest(folder / name) for name in assets(folder)},
        )
        with tempfile.NamedTemporaryFile(mode="w", dir=self.root, delete=False) as tmp:
            json.dump(info, tmp, sort_keys=True)
        os.replace(tmp.name, self.index)
        return True

    def restore(self, folder):
        try:
            manifest = json.loads(self.index.read_text())
            src = (self.root / manifest["directory"]).resolve()
            if (
                src.parent != self.root
                or manifest["source"] != self.version
                or folder.resolve().parent != self.root
                or src == folder.resolve()
            ):
                return
            names = assets(src)
            if set(names) != set(manifest["assets"]) or self.deps(src) != manifest["dependencies"]:
                return
            if folder.is_symlink() or any((folder / f).exists() or (folder / f).is_symlink() for f in names):
                return
            with tempfile.TemporaryDirectory(dir=folder) as name:
                staging = Path(name)
                for f in names:
                    if (src / f).is_symlink():
                        return
                    shutil.copyfile(src / f, staging / f)
                    if digest(staging / f) != manifest["assets"][f]:
                        return
                # No stale absolute path to the previous round's HDR.
                scene = json.loads((staging / "scene.json").read_text())
                if scene["environment"].get("hdri_path"):
                    scene["environment"]["hdri_path"] = str(folder / "world.hdr")
                    (staging / "scene.json").write_text(json.dumps(scene, indent=2))
                if self.signature() != self.version or self.deps(staging) != manifest["dependencies"]:
                    return
                for f in names:
                    os.replace(staging / f, folder / f)
            return manifest["summary"]
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return
