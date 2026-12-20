"""Background Blender process for trusted, local first-frame requests only.

Each request replaces the entire Main database. Only Blender and Python
initialization survive. A failure invalidates the process, never its inputs.
"""
import json
import os
from pathlib import Path
import runpy
import sys
import time


def rebase_images(bpy, original):
    """A temporary copy must resolve exactly the original image paths."""
    if bpy.data.libraries:
        raise ValueError("linked projects need their original Blender path")
    root = Path(original).parent
    for image in bpy.data.images:
        if image.packed_file or not image.filepath.startswith("//"):
            continue
        if image.source != "FILE" or image.has_data:
            raise ValueError("external image already loaded or not a file")
        # filepath_raw avoids loading image pixels while fixing the base.
        image.filepath_raw = str(root / image.filepath[2:])
    if any(p.startswith("//") for p in bpy.utils.blend_paths(absolute=False, packed=False)):
        raise ValueError("cannot relocate non-image Blender dependencies")


def load_materials(bpy, path):
    """A fresh UV host needs only local materials and their dependencies."""
    with bpy.data.libraries.load(path, link=False) as (source, target):
        names = list(source.materials)
        # Factory materials can otherwise cause a numeric suffix. Never do this
        # in a host that has opened a user file.
        for m in bpy.data.materials:
            if m.name in names:
                m.name = ".NB factory " + m.name
        target.materials = names[:]
    if not names or [m and m.name_full for m in target.materials] != names:
        raise ValueError("ambiguous or missing local material")
    return len(names)


def migrate_appended_lights(cycles, version):
    """Match Cycles' file-open migration, which does not run on local append."""
    if version <= (3, 5, 3) and not cycles.is_property_set("use_light_tree"):
        cycles.use_light_tree = False


def import_scene(bpy, path):
    if bpy.data.filepath:
        raise ValueError("scene append requires a fresh factory host")
    with bpy.data.libraries.load(path, link=False) as (source, target):
        names = list(source.scenes)
        if len(names) != 1:
            raise ValueError(f"expected a single scene, got {names}")
        for attr in ("scenes", "objects", "meshes", "cameras", "lights", "collections", "materials",
                     "worlds", "images", "node_groups"):
            used = set(getattr(source, attr))
            for item in getattr(bpy.data, attr):
                if item.name in used:
                    item.name = ".NB factory " + item.name
                    if item.name in used:
                        raise ValueError("conflicting factory ids")
        target.scenes = names[:]
    scene, = target.scenes
    # Blender retains a library record for the source of an append.
    # Only non-rendering brushes from that same source may stay linked.
    if (not scene or scene.name_full != names[0] or scene.library or
            any(Path(lib.filepath).resolve() != Path(path).resolve() for lib in bpy.data.libraries)
            or any(item.override_library or (item.library and not isinstance(item, bpy.types.Brush))
                   for item in bpy.data.user_map())
            or any(im.source == "FILE" and not im.packed_file and im.filepath for im in bpy.data.images)):
        raise ValueError("expected an unlinked local scene")
    # The host Main has the factory version. Only the appended source
    # knows the version which wrote the scene (including the subversion).
    if len(bpy.data.libraries) != 1:
        raise ValueError("expected one library version for the local scene")
    migrate_appended_lights(scene.cycles, tuple(bpy.data.libraries[0].version))
    return scene.name_full


def serve():
    import bpy
    here = Path(__file__).resolve().parent
    base = list(sys.path)
    import numpy  # load once, before reporting readiness
    # Load code only. Both engines receive the very first file path after READY.
    sys.path.insert(0, str(here))
    import mesh_stream
    import bulk_mesh
    # The native library contains code only. No file or data block has
    # been requested yet. Non-bulk users can run without the helper.
    if (here.parents[1] / "target/release/libnbmesh.dylib").is_file():
        bulk_mesh.library()
    sys.path[:] = base
    print("NB_HOST_READY", flush=True)
    number = 0
    staged = None
    while line := sys.stdin.readline():
        packet = json.loads(line)
        split = packet.get("collection_worker", False)
        partial = packet.get("charts", False) and packet["job"].get("material_workers", False)
        count = objects = 0
        if (partial or split) and (number or staged is not None or bpy.data.filepath):
            raise ValueError("partial loading requires an unused factory host")
        if staged is None:
            opening = time.time_ns()
            if split:
                sys.path.insert(0, str(here))
                from collection_mesh import load_group, export_group
                scene, objects = load_group(bpy, packet["src"], packet["job"]["split_collection"],
                                            packet["job"], packet["started"])
            elif partial:
                count = load_materials(bpy, packet["src"])
            elif packet.get("job", {}).get("scene_only") and not packet["charts"]:
                job = packet["job"]
                if number or job.get("barrier") or not (job.get("shared_input") and job.get("split_collection")):
                    raise ValueError("require a fresh local split request")
                brushes = Path(bpy.utils.system_resource("DATAFILES")) / "assets/brushes"
                job["factory_brushes"] = [p for p in bpy.utils.blend_paths(absolute=True, packed=False)
                                          if Path(p).resolve().parent == brushes.resolve()]
                job["loaded_scene"] = import_scene(bpy, packet["src"])
                job["scene_source"] = str(Path(packet["src"]).resolve())
            elif bpy.ops.wm.open_mainfile(filepath=packet["src"], load_ui=False, use_scripts=False) != {"FINISHED"}:
                raise RuntimeError("failed to open Blender source")
            if original := packet.get("job", {}).get("image_source"):
                rebase_images(bpy, original)
            opened = time.time_ns()
            if packet.get("open_only"):
                if number:
                    raise ValueError("first-request barrier requires an unused host")
                staged = packet["src"]
                print("NB_ARMED", flush=True)
                continue
        elif staged != packet["src"] or not packet["job"].get("barrier"):
            raise ValueError("unexpected render following file load")
        elif not opened <= packet["started"]:
            raise ValueError("render requested before file was opened")
        job = packet["job"]
        number += 1
        cycles = job.get("engine") == "cycles"
        assert not job["edits"] and (cycles or (job["stream_charts"] and job["mip_size"]))
        script = here / "chart_stream.py" if packet["charts"] else here.parent / "production/capture.py"
        if cycles:
            assert not packet["charts"] and number == 1
            script = here.parent / "production/cycles.py"
        if not split:
            sys.path[:] = base
        for name in ("config", "materials", "chart_stream", "parallel_geometry", "portal"):
            sys.modules.pop(name, None)
        sys.argv[:] = [str(script), "--", json.dumps(job)]
        os.environ["NB_BENCH_LAUNCH_NS"] = str(packet["started"])
        os.environ["NB_FILE_OPEN_NS"] = str(packet["started"] if staged else opening)
        print("NB_OPEN " + json.dumps(dict(sequence=number, pid=os.getpid(), start=packet["started"],
                                          opening=opening, opened=opened, staged=bool(staged),
                                          material_count=count, mesh_count=objects)), flush=True)
        staged = None
        if split:
            export_group(bpy, scene, job, packet["started"])
            print("NB_HOST_DONE", flush=True)
            continue
        scope = runpy.run_path(str(script), run_name="__main__")
        if not packet["charts"] and not cycles:
            bpy.utils.unregister_class(scope["Capture"])
        del scope
        print("NB_HOST_DONE", flush=True)


if __name__ == "__main__":
    serve()
