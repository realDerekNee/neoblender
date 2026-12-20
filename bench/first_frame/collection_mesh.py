"""Independent mesh collection on a fresh Blender host.

The caller supplies a collection name, never a list of geometry or material
slots. Both processes read the same file. Only the primary translates
materials and determines the order in the final stream.
"""
import json
import sys
import time
import traceback
from pathlib import Path


def check_group(collection):
    # A deliberately narrow path for local, static assemblies.
    # Allow shade smoothing graphs, but no object reads or shared inputs.
    safe_nodes = {"NodeGroupInput", "NodeGroupOutput", "GeometryNodeSetShadeSmooth",
                  "GeometryNodeInputMeshEdgeAngle", "GeometryNodeInputEdgeSmooth",
                  "GeometryNodeInputShadeSmooth", "FunctionNodeBooleanMath", "FunctionNodeCompare"}
    if not collection or collection.children or collection.hide_render or not collection.objects:
        raise ValueError("expected a nonempty leaf collection")
    items = list(collection.objects)
    for o in items:
        if (o.type != "MESH" or o.parent or o.constraints or o.animation_data or o.rigid_body
                or o.hide_render or not o.visible_shadow or o.data.shape_keys or o.data.animation_data
                or o.data.color_attributes or o.instance_type != "NONE" or len(o.users_collection) != 1
                or len(o.material_slots) != 1 or not o.material_slots[0].material):
            raise ValueError(f"non-isolated mesh {o.name}")
        for mod in o.modifiers:
            if not mod.show_render or mod.type in ("SUBSURF", "SOLIDIFY", "CORRECTIVE_SMOOTH", "MULTIRES", "SKIN"):
                continue
            if mod.type == "SHRINKWRAP" and mod.target in items and not mod.auxiliary_target:
                continue
            if (mod.type != "NODES" or not mod.node_group or mod.node_group.animation_data
                    or any(n.bl_idname not in safe_nodes for n in mod.node_group.nodes)):
                raise ValueError(f"dependent modifier on {o.name}")
    return items


def plan(scene, name):
    """Validate draw order and isolate the requested collection, after hints."""
    if (len(scene.view_layers) != 1 or scene.render.use_simplify or scene.collection.objects
            or any(c.children or c.hide_render for c in scene.collection.children)):
        raise ValueError("split requires a flat local scene with one view layer")
    group = scene.collection.children.get(name)
    items = check_group(group)
    layer = scene.view_layers[0].layer_collection
    if any(c.exclude or c.holdout or c.indirect_only for c in layer.children):
        raise ValueError("unsupported view layer overrides")
    # Every draw must match the order predicted here, including the prefix
    # and suffix outside the collection. Validate again after the walk.
    meshes = []
    for o in scene.objects:
        if o.type not in ("LIGHT", "CAMERA", "MESH") or o.instance_type != "NONE" or o.hide_render:
            raise ValueError("nonlinear instance order")
        if o.parent in items or o.constraints or o.animation_data:
            raise ValueError("object dependencies cross collection boundary")
        for m in o.modifiers:
            if m.type == "SKIN" and m.show_render and o not in items:
                raise ValueError("keep Skin modifiers in the serial collection")
            if m.type == "SHRINKWRAP" and (o not in items and m.target in items or m.auxiliary_target):
                raise ValueError("shrinkwrap target is in split collection")
            if m.type == "NODES" and (not m.node_group or any(
                    n.bl_idname in ("GeometryNodeObjectInfo", "GeometryNodeCollectionInfo", "GeometryNodeGroup")
                    for n in m.node_group.nodes)):
                raise ValueError("external geometry node dependency")
            if m.type not in ("SHRINKWRAP", "NODES", "MULTIRES", "SKIN", "SUBSURF", "SOLIDIFY",
                              "CORRECTIVE_SMOOTH", "BEVEL"):
                raise ValueError("unknown modifier dependency")
        if o.type == "MESH":
            meshes.append(o.name_full)
    first = meshes.index(items[0].name_full)
    if meshes[first:first+len(items)] != [o.name_full for o in items]:
        raise ValueError("collection does not form a single contiguous range")
    layer.children[name].exclude = True
    return items, first, meshes


def load_group(bpy, path, name, job, started):
    with bpy.data.libraries.load(path, link=False) as (source, target):
        if name not in source.collections:
            raise ValueError("missing mesh collection")
        target.collections = [name]
        if job.get("static_mesh"):
            for ids, names in ((bpy.data.materials, source.materials), (bpy.data.objects, source.objects)):
                for item in ids:
                    if item.name in names:
                        item.name = ".NB factory " + item.name
            names = list(source.objects)
            target.objects = names[:]
    if job.get("static_mesh"):
        import static_mesh
        if [o and o.name_full for o in target.objects] != names:
            raise ValueError("ambiguous object IDs")
        static_mesh.export(target.objects, job, started, bpy.app.version)
    collection, = target.collections
    if collection is None or collection.name_full != name:
        raise ValueError("ambiguous mesh collection")
    items = check_group(collection)
    scene = bpy.data.scenes.new("NB collection")
    scene.collection.children.link(collection)
    camera = bpy.data.objects.new("NB stub", bpy.data.cameras.new("NB stub"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene, len(items)


def export_group(bpy, scene, job, start):
    import numpy as np
    from bulk_mesh import Batch
    profile = dict(triangulate_ms=0., write_ms=0.)
    parts = []
    folder = Path(job["out"])
    before = time.time_ns()

    class Split(bpy.types.RenderEngine):
        bl_idname = "NB_MESH_PART"
        bl_label = "NeoBlender mesh worker"

        def render(self, dg):
            try:
                if dg.mode != "RENDER":
                    raise ValueError("expected render geometry")
                entered = time.time_ns()
                profile["graph_eval_ms"] = (entered-before)/1e6
                with (folder/"collection.raw").open("w+b") as f, Batch(
                        f, profile, bpy.app.version[:2] == (5, 3) and sys.byteorder == "little") as batch:
                    for instance in dg.object_instances:
                        o = instance.object
                        if o.type == "CAMERA":
                            continue
                        if o.type != "MESH" or not instance.show_self or instance.is_instance:
                            raise ValueError("unexpected mesh instance")
                        record = batch.get(o.data)
                        if not record or len(o.data.loop_triangles) <= 16:
                            raise ValueError("cannot split empty meshes or chart planes")
                        matrix = np.array(instance.matrix_world, np.float32)
                        rot = matrix[:3, :3]
                        if not np.isfinite(matrix).all() or abs(np.linalg.det(rot)) < 1.e-18:
                            raise ValueError("invalid mesh transform")
                        (slot, loops), = record[-1]
                        if slot != 0:
                            raise ValueError("unexpected material index")
                        batch.submit(record, loops, matrix, np.linalg.inv(rot), np.linalg.det(rot) < 0)
                        parts.append([o.name_full, o.material_slots[0].material.name_full, len(loops)])
                profile["mesh_ms"] = (time.time_ns()-entered)/1e6
                self.end_result(self.begin_result(0, 0, 1, 1))
            except Exception:
                profile["error"] = traceback.format_exc()

    bpy.utils.register_class(Split)
    try:
        scene.render.engine = Split.bl_idname
        scene.render.resolution_x = scene.render.resolution_y = 8
        scene.render.resolution_percentage = 100
        bpy.ops.render.render(scene=scene.name)
        if "error" in profile or not parts:
            raise ValueError(profile.get("error", "empty collection"))
        profile["ready_ms"] = (time.time_ns()-start)/1e6
        tmp = folder / "collection.partial"
        tmp.write_text(json.dumps(dict(parts=parts, start=start, stages=profile), allow_nan=False))
        tmp.replace(folder / "collection.json")
        print("RESULT " + json.dumps(profile), flush=True)
    finally:
        bpy.utils.unregister_class(Split)


def insert(folder, start, items, blocks, profile):
    """Fill reserved block lengths only after the main batch is complete."""
    begin = time.perf_counter()
    path = folder / "collection.json"
    while not path.exists():
        if time.perf_counter() - begin > 10:
            raise TimeoutError("collection worker did not publish")
        time.sleep(.001)
    row = json.loads(path.read_text())
    if row["start"] != start or len(items) != len(row["parts"]) or len(blocks) != len(items):
        raise ValueError("stale or incomplete geometry")
    profile["collection_wait_ms"] = 1000 * (time.perf_counter()-begin)
    count = 0
    for obj, block, (name, key, triangles) in zip(items, blocks, row["parts"]):
        if (obj.name_full != name or obj.material_slots[0].material.name_full != key
                or block != [key, 0] or type(triangles) is not int or not 16 < triangles <= 6_000_000):
            raise ValueError("collection order, material or triangle count mismatch")
        count += triangles
    if (folder/"collection.raw").stat().st_size != count*96:
        raise ValueError("incomplete corner stream")
    for block, part in zip(blocks, row["parts"]):
        block[1] = part[2]
    return count
