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


MAX_EARLY_PAGES = 8


def portals_without_viewport(meshes):
    """Only unanimated, unparented sky cards can use their local basis directly."""
    import bpy
    import portal
    materials = {m.as_pointer() for m in bpy.data.materials if portal.emission_of(m)}
    if not materials:
        return None, False
    cards = [o for o in meshes if any(s.material and s.material.as_pointer() in materials
                                      for s in o.material_slots)]
    if all(not (o.parent or o.constraints or o.animation_data or o.rigid_body or o.modifiers
                or o.data.shape_keys or o.data.animation_data) for o in cards):
        return portal.find(cards, static_basis=True), True
    bpy.context.view_layer.update()
    return portal.find(cards), False


def stage_empty():
    # Background operators can otherwise evaluate the user's entire viewport
    # graph in addition to the requested render graph, even for unlit bakes.
    import bpy
    if bpy.context.window is not None:
        bpy.context.window.scene = bpy.data.scenes.new("NB staging")


def source_objects(scene):
    for item in scene.objects:
        if item.hide_render:
            continue
        group = item.instance_collection if item.instance_type == "COLLECTION" else None
        for obj in group.all_objects if group else (item,):
            if not obj.hide_render:
                yield obj, None


def evaluated_objects(graph):
    # Process the current object before Blender advances the instance iterator.
    for instance in graph.object_instances:
        if instance.show_self:
            yield instance.object, (instance.random_id & 0xFFFFFFFF) / 4294967295.


def instance_guess(index):
    """Cover the unit interval in mirrored base-two van der Corput order."""
    value, weight = 1., .5
    while index:
        value -= weight * (index & 1)
        weight *= .5
        index >>= 1
    return value


def early_pages(objects, speculate=False):
    """Predict bake inputs only. The actual graph must confirm every page."""
    from materials import Materials, gradient_coords
    import numpy as np

    mats = Materials()
    instances = {}

    def complete():
        return [manifest(mats, p) for p in range(min(len(mats.tiles) // PAGE, MAX_EARLY_PAGES))]

    for index, (obj, rand) in enumerate(objects):
        if index >= 1024 or obj.type == "CURVES":
            return complete(), False
        if obj.type != "MESH":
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
            return complete(), False
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None:
                continue
            if len(mesh.polygons) <= 16 and len(mesh.vertices) <= 64:
                xyz = np.array([v.co[:] for v in mesh.vertices], np.float32)
                plane = gradient_coords(mat, xyz)
                if plane is not None:
                    # Only direct input meshes still need an extrusion estimate.
                    if rand is None:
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
                    sample = rand
                    if cuts and sample is None:
                        if not speculate:
                            return complete(), True
                        # Only the order in which intervals are first visited
                        # matters. The worker bakes the exact bin midpoint.
                        key = mat.name_full
                        instances[key] = instances.get(key, 0) + 1
                        sample = instance_guess(instances[key])
                    mats.overlay_variant(mat, socket, cuts, sample if sample is not None else 0.5)
            if len(mats.tiles) >= PAGE * MAX_EARLY_PAGES:
                return complete(), False
    mats.append_specular()
    count = min((len(mats.tiles) + PAGE - 1) // PAGE, MAX_EARLY_PAGES)
    return [manifest(mats, p) for p in range(count)], False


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
        self.hinted = 0
        self.needs_instances = False

    def hint(self, objects, speculate=False):
        if self.pages:
            raise ValueError("hints must precede evaluated pages")
        try:
            plan, self.needs_instances = early_pages(objects, speculate)
            lines = [json.dumps(dict(data, hint=True), allow_nan=False) for data in plan[self.hinted:]]
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError) as exc:
            print("Skipping chart prediction", str(exc), flush=True)
            return
        for line in lines:
            print("CHART_HINT " + line, flush=True)
            self.hinted += 1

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


def validate_route(route, widths, count):
    if (not widths or len(route) != len(widths) or not 0 < count <= 4
            or any(type(i) is not int or not 0 <= i < count for i in route)):
        raise ValueError("one valid worker per preview page required")


def owner(page, count, route):
    # A speculative plan can be longer than the evaluated tile list.
    return route[page] if page < len(route) else page % count


def read_plan(out, started):
    path = out / "plan.ready"
    before = time.perf_counter()
    while not path.is_file():
        if time.perf_counter()-before > 5:
            raise ValueError("missing chart plan")
        time.sleep(.00025)
    plan = json.loads(path.read_text())
    if plan["start"] != started or len(plan["pages"]) > MAX_EARLY_PAGES:
        raise ValueError("invalid chart plan")
    return plan


class ChartCache:
    """Per-request, per-worker. Never share materials across inputs or jobs."""

    def __init__(self, release):
        self.held = {}
        self.release = release

    def take(self, data):
        item = self.held.pop(data["page"], None)
        if item:
            actual, scene = item
            if actual == data:
                return scene
            self.release(*scene)
        return None

    def put(self, data, scene):
        previous = self.take(data)
        if previous:
            self.release(*previous)
        if len(self.held) >= 4:
            self.release(*scene)
        else:
            self.held[data["page"]] = data, scene

    def clear(self):
        while self.held:
            _, scene = self.held.popitem()[1]
            self.release(*scene)


def worker():
    import bpy
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
    from config import job, sc, out
    from materials import Materials, release_chart, upgrade_chart, world
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "interop/web"))
    import portal

    if sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF":
        raise ValueError("only CPU 4x4 charts are supported")
    # The render graph needs serial subdivision, but the independent
    # panorama can use the full chart pool while geometry is evaluated.
    workers, slot = job["chart_workers"], job["chart_slot"]
    count = workers - int(bool(job.get("world_worker")))
    route = job.get("page_route", [])
    if route:
        validate_route(route, job.get("preview_pages"), count)
    assigned = [p for p, worker in enumerate(route) if worker == slot]
    world_worker_ms, environment = 0., None
    # Let the first page start during the panorama on the other worker.
    if job.get("material_workers"):
        # The geometry host is the sole owner of the scene and environment.
        stage_empty()
        environment = {}
    elif slot == workers - 1:
        begin = time.perf_counter()
        meshes = [obj for obj in sc.objects if obj.type == "MESH"]
        if job.get("render_graph_only"):
            cards, _ = portals_without_viewport(meshes)
            stage_empty()
        else:
            if any(portal.emission_of(m) is not None for m in bpy.data.materials):
                bpy.context.view_layer.update()
            cards = portal.find(meshes)
        portal.apply(sc, cards, meshes)
        environment = world(sc.world)
        if job.get("stream_mesh"):
            # The HDR writer has closed. Only this worker publishes a hint.
            stage = out / "world.tmp"
            stage.write_text(json.dumps(environment, allow_nan=False))
            os.replace(stage, out / "world.ready")
        world_worker_ms = 1000 * (time.perf_counter() - begin)
    elif job.get("render_graph_only"):
        stage_empty()
    by_name = {m.name_full: m for m in bpy.data.materials}
    if len(by_name) != len(bpy.data.materials):
        raise ValueError("ambiguous linked material")
    render_ms = bake_ms = 0.
    start = int(os.environ["NB_BENCH_LAUNCH_NS"])
    first = None
    tiles = 0
    low = job.get("mip_size", 0)
    timings = []
    predicted = {}
    cache = ChartCache(release_chart)
    retired = []
    attempted = reused = 0
    plan_ms = 0.

    def stats():
        return dict(tiles=tiles, worker_plan_ms=plan_ms, tile_render_ms=render_ms, material_ms=bake_ms,
                    early_pages=attempted, reused_pages=reused, page_times=timings,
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
        widths = job.get("preview_pages", [])
        # Speculation can predict more pages than the graph finally emits.
        size = widths[data["page"]] if low and data["page"] < len(widths) else low or 384
        previous = cache.take(data) if not low else None
        if previous:
            t = time.perf_counter()
            try:
                upgrade_chart(previous[0], out / f"tiles{data['page']}.tga")
                render_ms += 1000 * (time.perf_counter()-t)
            finally:
                # Release after publishing the complete file below.
                retired.append(previous)
        else:
            keep = [] if low and job.get("keep_charts") else None
            if mats.bake(sc, size=size, threads=job["bake_threads"], first_page=data["page"],
                         prefix=prefix, retain=keep) != 4:
                raise ValueError("incompatible chart layout")
            if keep:
                cache.put(data, keep[0])
            render_ms += mats.render_ms
        duration = (time.perf_counter() - before) * 1000
        bake_ms += duration
        timings.append(dict(page=data["page"], size=size, retained=bool(previous),
                            prefix=prefix, worker=slot, duration_ms=duration,
                            finished_ms=(time.time_ns()-start)/1e6))

    i = 0
    if job.get("worker_plan"):
        # The first full chart reader may start before the world bake,
        # and before the main graph has even registered its render engine.
        # Only speculative bakes use this manifest. Each evaluated page
        # must still confirm its exact inputs through publish_prediction.
        if slot == 0:
            before = time.perf_counter()
            try:
                hints, _ = early_pages(source_objects(sc), True)
                encoded = json.dumps(dict(start=start, pages=hints), allow_nan=False)
            except (ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError):
                encoded = json.dumps(dict(start=start, pages=[]))
            tmp = out / "plan.tmp"
            tmp.write_text(encoded)
            os.replace(tmp, out / "plan.ready")
            plan_ms = 1000*(time.perf_counter()-before)
        planned = []
        for page, data in enumerate(read_plan(out, start)["pages"]):
            if data["page"] != page:
                raise ValueError("out-of-order preview plan")
            if owner(page, count, route) == slot and all(row[0] in by_name for row in data["rows"]):
                attempted += 1
                if job.get("stack_preview") and page < len(job["preview_pages"]):
                    planned.append(data)
                else:
                    bake(data, "predicted")
                    predicted[page] = data
        if planned:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from preview_sheet import stack, bake_stack
            widths = job["preview_pages"]
            for batch in stack(planned, widths):
                head = batch[0]
                if len(batch) == 1 and len(head["rows"]) > 12:
                    bake(head, "predicted")
                else:
                    begin = time.perf_counter()
                    if first is None:
                        first = (time.time_ns()-start)/1e6
                    pitch = widths[head["page"]]
                    render_ms += bake_stack(sc, out, batch, by_name, pitch, job["bake_threads"])
                    duration = (time.perf_counter()-begin)*1000
                    done = (time.time_ns()-start)/1e6
                    bake_ms += duration
                    for n, item in enumerate(batch):
                        timings.append(dict(page=item["page"], size=pitch, retained=False,
                                       prefix="predicted", worker=slot, duration_ms=duration if n == 0 else 0.,
                                       sheet=head["page"], finished_ms=done))
                for item in batch:
                    predicted[item["page"]] = item
    for line in sys.stdin:
        if job.get("blender_pool") and line.strip() == "END":
            break
        if line.strip() == "PREVIEW":
            if not low:
                raise ValueError("unexpected end of preview")
            for hint in predicted.values():
                publish_prediction(out, hint, None)
            predicted.clear()
            print("MIP " + json.dumps(stats()), flush=True)
            timings.clear()
            # new_scene workers are single-use. Do not lower the priority
            # of a persistent host that will later serve another preview.
            if job.get("background_refine") and job.get("worker_plan"):
                try:
                    os.nice(10)
                except (AttributeError, OSError):
                    pass
            low = i = tiles = 0
            attempted = reused = 0
            first = None
            render_ms = bake_ms = 0.
            continue
        data = json.loads(line)
        if data.pop("hint", False):
            p = data["page"]
            if (not job.get("early_materials") or not low or i or not 0 <= p < MAX_EARLY_PAGES
                    or owner(p, count, route) != slot or p in predicted or not 1 <= len(data["rows"]) <= PAGE):
                raise ValueError("unexpected chart hint")
            if all(row[0] in by_name for row in data["rows"]):
                attempted += 1
                bake(data, "predicted")
                predicted[p] = data
            continue
        if route and i >= len(assigned):
            raise ValueError("page outside stream plan")
        page = assigned[i] if route else i * count + slot
        if slot >= count or data["page"] != page or tiles != PAGE * i or not 1 <= len(data["rows"]) <= PAGE:
            raise ValueError("out-of-order or short interior page")
        if publish_prediction(out, predicted.pop(page, None), data):
            reused += 1
        else:
            bake(data, "mip" if low else "tiles")
        tiles += len(data["rows"])
        i += 1
        if job.get("mip_size") and not low:
            print("PAGE " + str(page), flush=True)
    cache.clear()
    for scratch in retired:
        release_chart(*scratch)
    print("RESULT " + json.dumps(stats()), flush=True)


if __name__ == "__main__":
    worker()
