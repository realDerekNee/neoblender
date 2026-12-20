"""Issue complete 4x4 UV pages in production slot order as the render graph walks.

No Blender object or pointer crosses the process boundary. Each page carries
the source identity, socket and all geometry-dependent inputs used by bake().
"""
import json
import os
import sys
import time
from pathlib import Path

PAGE = 16


def has_glass(materials):
    """An early compilation hint. Dispatch still derives the real flags."""
    for mat in materials:
        if not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type in ("BSDF_GLASS", "BSDF_REFRACTION"):
                return True
            if node.type == "BSDF_PRINCIPLED":
                socket = node.inputs.get("Transmission Weight")
                if socket and (socket.is_linked or socket.default_value > 1.e-5):
                    return True
    return False


def manifest(materials, page):
    rows = materials.tiles[page * PAGE:(page + 1) * PAGE]
    names = [m.name_full for m, *_ in rows]
    planes = {name: [lo.tolist(), hi.tolist()] for name, (lo, hi) in materials.planes.items()
              if name in names}
    return dict(page=page, rows=[[m.name_full, n, i, k] for m, n, i, k in rows], planes=planes,
                hair=sorted(set(names) & materials.hair_grid),
                bump=sorted({n for n in names if materials.table[n].get("displacement_bump")}))


def early_page(scene, page):
    """A bounded CPU guess from *original* objects, never a source of geometry.

    Evaluate one complete first page per worker. Instance order, modifiers,
    material overrides and linked nodes can invalidate any guess. Only the
    exact bake inputs from the evaluated page can authorize publication.
    """
    from materials import Materials, gradient_coords
    import numpy as np

    mats = Materials()
    remaining = 256
    for item in scene.objects:
        if item.hide_render:
            continue
        group = item.instance_collection if item.instance_type == "COLLECTION" else None
        for obj in group.all_objects if group else (item,):
            remaining -= 1
            if remaining < 0:
                return None
            if obj.hide_render or obj.type != "MESH":
                continue
            if not obj.visible_shadow and not (
                obj.visible_camera and (obj.visible_diffuse or (not obj.visible_transmission and obj.visible_glossy))
            ):
                continue
            mesh = obj.data
            # Skin and Solidify may introduce faces and material slots.
            if not mesh.polygons and not obj.modifiers:
                continue
            if len(obj.material_slots) > 64:
                return None
            for slot in obj.material_slots:
                mat = slot.material
                if mat is None:
                    continue
                if len(mesh.polygons) <= 16 and len(mesh.vertices) <= 64:
                    xyz = np.array([v.co[:] for v in mesh.vertices], np.float32)
                    plane = gradient_coords(mat, xyz)
                    if plane is not None:
                        # Predict the domain of an extruded XY plane. The
                        # evaluated bounds below must agree even along Z.
                        for mod in obj.modifiers:
                            if mod.type == "SOLIDIFY" and mod.show_render:
                                plane[0][2] += mod.thickness * (mod.offset - 1) / 2
                                plane[1][2] += mod.thickness * (mod.offset + 1) / 2
                        mats.planes[mat.name_full] = plane
                mats.lookup(mat)
                overlay = mesh.color_attributes and mats.corner_overlay(mat)
                if overlay:
                    name, _, socket, cuts, _ = overlay
                    if mesh.color_attributes.get(name):
                        mats.overlay_variant(mat, socket, cuts, 0.5)
                if len(mats.tiles) >= (page + 1) * PAGE:
                    return manifest(mats, page)
    return None


def publish_prediction(folder, prediction, actual):
    if prediction is None:
        return False
    page = prediction["page"]
    path = folder / f"predicted{page}.tga"
    if actual != prediction:
        path.unlink(missing_ok=True)
        return False
    os.replace(path, folder / f"mip{page}.tga")
    return True


class Pages:
    def __init__(self, materials):
        self.materials = materials
        self.pages = []

    def flush(self, final=False):
        mats = self.materials
        if final:
            mats.append_specular()
            # Instances later in a graph can supply a different plane. Do
            # not render or cache a scene assembled from inconsistent pages.
            if any(data != manifest(mats, i) for i, data in enumerate(self.pages)):
                raise ValueError("chart inputs changed, use serial baking")
        limit = (len(mats.tiles) + (PAGE - 1 if final else 0)) // PAGE
        for page in range(len(self.pages), limit):
            data = manifest(mats, page)
            print("CHART " + json.dumps(data, allow_nan=False), flush=True)
            self.pages.append(data)


def worker():
    import bpy
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
    from config import job, sc, out
    from materials import Materials, world
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "interop/web"))
    import portal

    if sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF":
        raise ValueError("only CPU 4x4 charts are supported")
    # The render graph needs serial subdivision, but the independent
    # panorama can use the full chart pool while geometry is evaluated.
    count, slot = job["chart_workers"], job["chart_slot"]
    world_worker_ms, environment = 0., None
    # Let the first page start during the panorama on the other worker.
    if slot == count - 1:
        begin = time.perf_counter()
        meshes = [obj for obj in sc.objects if obj.type == "MESH"]
        if any(portal.emission_of(m) is not None for m in bpy.data.materials):
            bpy.context.view_layer.update()
        portal.apply(sc, portal.find(meshes), meshes)
        environment = world(sc.world)
        world_worker_ms = 1000 * (time.perf_counter() - begin)
    by_name = {m.name_full: m for m in bpy.data.materials}
    if len(by_name) != len(bpy.data.materials):
        raise ValueError("ambiguous linked material")
    render_ms = bake_ms = 0.
    start = int(os.environ["NB_BENCH_LAUNCH_NS"])
    first = None
    tiles = 0
    low = job.get("mip_size", 0)
    predicted = None
    plan_ms = 0.
    attempted = reused = 0

    def stats():
        return dict(tiles=tiles, tile_render_ms=render_ms, material_ms=bake_ms,
                    early_pages=attempted, reused_pages=reused, plan_ms=plan_ms,
                    environment=environment, world_worker_ms=world_worker_ms,
                    first_chart_ms=first, charts_done_ms=(time.time_ns()-start)/1e6)

    def bake(data, prefix):
        nonlocal first, render_ms, bake_ms
        before = time.perf_counter()
        if first is None:
            first = (time.time_ns() - start) / 1e6
        mats = Materials()
        for name, node, index, field in data["rows"]:
            mats.tiles.append((by_name[name], node, index, field))
            mats.table[name] = dict(displacement_bump=name in data["bump"])
        if data["planes"]:
            import numpy as np
            mats.planes = {name: np.array(plane, dtype=np.float32) for name, plane in data["planes"].items()}
        mats.hair_grid.update(data["hair"])
        if mats.bake(sc, size=low or 384, threads=job["bake_threads"], first_page=data["page"],
                     prefix=prefix) != 4:
            raise ValueError("incompatible chart layout")
        render_ms += mats.render_ms
        bake_ms += (time.perf_counter() - before) * 1000

    if low and job.get("early_materials"):
        before = time.perf_counter()
        try:
            predicted = early_page(sc, slot)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError) as exc:
            print("Skipping chart prediction", str(exc), flush=True)
        plan_ms = (time.perf_counter() - before) * 1000
        if predicted is not None:
            attempted = 1
            bake(predicted, "predicted")

    i = 0
    for line in sys.stdin:
        if job.get("blender_pool") and line.strip() == "END":
            break
        if line.strip() == "PREVIEW":
            if not low:
                raise ValueError("unexpected end of preview")
            publish_prediction(out, predicted, None)
            predicted = None
            print("MIP " + json.dumps(stats()), flush=True)
            low = i = tiles = 0
            attempted = reused = 0
            plan_ms = 0.
            first = None
            render_ms = bake_ms = 0.
            continue
        data = json.loads(line)
        page = i * count + slot
        if data["page"] != page or tiles != PAGE * i or not 1 <= len(data["rows"]) <= PAGE:
            raise ValueError("out-of-order or short interior page")
        if publish_prediction(out, predicted, data):
            reused += 1
        else:
            bake(data, "mip" if low else "tiles")
        predicted = None
        tiles += len(data["rows"])
        i += 1
        if job.get("mip_size") and not low:
            print("PAGE " + str(page), flush=True)
    print("RESULT " + json.dumps(stats()), flush=True)


if __name__ == "__main__":
    worker()
