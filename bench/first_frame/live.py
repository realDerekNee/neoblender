"""Small RNA edits in an already open Blender. One renderer, one scene, no socket."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
import edit
from materials import Materials, active, blank


def patch(bridge, spec, change, stages):
    kind = change["kind"]
    sc, out = bridge.sc, bridge.out
    before = time.perf_counter_ns()
    obj = edit.apply(sc, change)
    stages["apply_ms"] = (time.perf_counter_ns()-before)/1e6
    if kind == "node":
        # A rewire on the final BSDF color input cannot affect other sockets.
        # Keep its original subpixel sampling pattern and page coordinate.
        root = active(obj.node_tree, "OUTPUT_MATERIAL")
        target = obj.node_tree.nodes[change["node"]]
        branches = [link.from_node for socket in root.inputs[1:] for link in socket.links] if (
            root and root.type == "MIX_SHADER") else []
        if ((target != root and target not in branches) or target.type not in ("BSDF_DIFFUSE", "BSDF_PRINCIPLED")
                or change["input"] not in ("Base Color", "Color")
                or any(k.startswith(obj.name_full + " [") for k in spec["materials"])
                or (sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF")):
            raise ValueError("unsupported material dependency")
        source = Materials()
        params = source.table[source.lookup(obj)]
        tile = spec["materials"][obj.name_full]["base_tile"]
        mat, node, index, field = source.tiles[params["base_tile"]]
        if (spec["tile_sources"][tile] != [mat.name_full, node, index, field] or field != "Color"
                or node != target.name or target.inputs[index].name != change["input"]
                or mat.name_full in spec["chart_domains"]):
            raise ValueError("chart dependencies changed")
        if change.get("undo"):
            # Restoring the original link recovers the immutable chart
            # produced by the full capture. Only the renderer reads it.
            return dict(kind=kind, tile=tile, restore=True)
        source.tiles = [(mat, node, index, field)]
        source.specular_tiles.clear()
        source.bake(sc, threads=10, first_page=tile, prefix="patch", crop=tile % 16)
        return dict(kind=kind, tile=tile)
    if kind == "material":
        # Only a constant socket of the actual surface can change. In
        # particular, never skip a rebake for a Mix Shader or an image.
        node = active(obj.node_tree, "OUTPUT_MATERIAL")
        if (not node or node.name != change["node"] or node.type not in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE")
                or obj.name_full not in spec["materials"]
                or any(k.startswith(obj.name_full + " [") for k in spec["materials"])):
            raise ValueError("requires recapture of derived channels")
        source = Materials()
        params = source.table[source.lookup(obj)]
        key = {"Base Color": "base_color", "Color": "base_color", "Roughness": "roughness"}[change["input"]]
        if key == "roughness" and node.type != "BSDF_PRINCIPLED":
            raise ValueError("unsupported diffuse roughness")
        return dict(kind=kind, name=obj.name_full, **{"color" if key == "base_color" else key: params[key]})
    if kind == "camera":
        if obj.data.animation_data:
            raise ValueError("animated optics or focus targets require evaluated inputs")
        bridge.camera(obj)
        return dict(kind=kind, **{k: bridge.result[k] for k in ("camera", "shift", "near")})
    if kind == "light":
        index, = [i for i, entry in enumerate(spec["lights"]) if entry["id"] == str(i) + obj.name]
        bridge.lights.clear()
        bridge.profiles.clear()
        bridge.lamp(obj, obj.matrix_basis)
        light, = bridge.lights
        light["id"] = spec["lights"][index]["id"]
        return dict(kind=kind, index=index, light=light, axis=bridge.profiles[0]["axis"])
    # This path accepts independent, unmodified meshes. It emits just the
    # requested evaluated blocks, using the full exporter for corner rounding.
    (_, first, end, instance), = [row for row in spec["owners"] if row[0] == obj.name_full]
    if instance or obj.data.color_attributes or obj.data.shape_keys:
        raise ValueError("instances, shape keys and corner overlays require recapture")
    bridge.blocks.clear()
    bridge.result["triangles"] = 0
    before = time.perf_counter_ns()
    with (out / "patch.bin").open("w+b") as stream:
        if bridge.job.get("local_edits"):
            from bulk_mesh import Batch
            stats = dict(write_ms=0., triangulate_ms=0.)
            borrow = bpy.app.version[:2] == (5, 3) and sys.byteorder == "little"
            # Fresh pointers after the edit. Never retain Blender-owned
            # storage across a topology operation or camera switch.
            with Batch(stream, stats, borrow, patch=True) as batch:
                bridge.geometry(stream, obj, obj.matrix_basis, obj.data, {"batch": batch})
            stages.update(read_ms=stats["bulk_read_ms"], expand_ms=stats["bulk_expand_ms"])
        else:
            bridge.geometry(stream, obj, obj.matrix_basis, obj.data)
    stages["mesh_patch_ms"] = (time.perf_counter_ns()-before)/1e6
    if kind == "topology":
        before = spec["blocks"][first:end]
        if (len(before) != 1 or len(bridge.blocks) != 1 or len(bridge.blocks[0]) != 2
                or before[0][0] != bridge.blocks[0][0] or max(bridge.blocks[0][1], before[0][1]) > 65536
                or before[0][0] in spec["chart_domains"] or before[0][0] in bridge.materials.planes):
            raise ValueError("topology patch requires a stable material and one slot")
        return dict(kind=kind, first=first, end=end, blocks=list(bridge.blocks))
    if bridge.blocks != spec["blocks"][first:end]:
        raise ValueError("block layout changed")
    return dict(kind=kind, first=first, end=end)


def commands(sc, job):
    if job.get("interactive"):
        yield from sys.stdin
        return
    for _ in range(job["repeat"]):
        # Restore each prior state, in reverse order. Every timing is for
        # an actual edit, and undo uses the same path as a forward change.
        undo = []
        for change in job["sequence"]:
            previous = change.copy()
            if change["kind"] in ("node", "topology"):
                previous["undo"] = True
            elif change["kind"] == "camera":
                previous = dict(kind="camera", name=sc.camera.name)
                if "lens" in change:
                    previous["lens"] = sc.camera.data.lens
            elif change["kind"] == "material":
                m = bpy.data.materials[change["name"]]
                v = m.node_tree.nodes[change["node"]].inputs[change["input"]].default_value
                previous["value"] = list(v) if hasattr(v, "__len__") else v
            else:
                previous["value"] = sc.objects[change["name"]].location[change["axis"]]
            undo.append(previous)
            yield change
        yield from reversed(undo)


def run(bridge, job):
    folder = Path(job["out"])
    spec = json.loads((folder / "scene.json").read_text())
    # Blender may have skipped viewport evaluation on open. Resolve the
    # active camera once, outside edit timing.
    if job.get("local_edits"):
        from bulk_mesh import library
        library()
    edit.stage_cameras(bridge.sc, job["sequence"])
    bpy.context.view_layer.update()
    cmd = ["target/release/examples/production", json.dumps(dict(job, direct=True, live=True))]
    frames = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            if any(op["kind"] == "node" for op in job["sequence"]) or job.get("interactive"):
                # Keep render operators from evaluating the entire viewport
                # on a color edit. Initialize CPU Cycles on an empty film
                # while the renderer prepares the base frame. No input or
                # result of an edit has been computed at this point.
                staging = blank("live")
                staging.render.resolution_x = staging.render.resolution_y = 8
                bpy.context.window.scene = staging
                # Initialize the chart writer and Standard color transform
                # on the same empty film. This touches no scene textures.
                staging.view_settings.view_transform = "Standard"
                staging.render.image_settings.file_format = "TARGA_RAW"
                staging.render.image_settings.color_mode = "RGB"
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    staging.render.filepath = str(Path(tmp, "empty.tga"))
                    bpy.ops.render.render(scene=staging.name, write_still=True)
            if child.stdout.readline().strip() != "READY":
                raise RuntimeError("renderer did not initialize")
            print("LIVE_READY", flush=True)
            for item in commands(bridge.sc, job):
                t = time.perf_counter_ns()
                change = json.loads(item) if isinstance(item, str) else item
                stages = {}
                payload = patch(bridge, spec, change, stages)
                sent = time.perf_counter_ns()
                child.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
                child.stdin.flush()
                line = child.stdout.readline()
                elapsed = (time.perf_counter_ns()-t)/1e6
                if not line.startswith("FRAME "):
                    raise RuntimeError("renderer rejected patch")
                row = json.loads(line[6:])
                row.update(edit=change, host_stages=stages, blender_ms=(sent-t)/1e6, edit_to_png_ms=elapsed)
                frames.append(row)
                print("EDIT " + json.dumps(row), flush=True)
        finally:
            child.stdin.close()
        first = child.stdout.readline()
        if child.wait() or not first.startswith("RESULT "):
            raise RuntimeError("renderer failed")
    print("RESULT " + json.dumps(dict(frames=frames, first=json.loads(first[7:]))))
