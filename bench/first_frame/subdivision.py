"""Single-threaded subdivision sidecar for an otherwise parallel render graph.

Both hosts open this request's original file. Only object-space data from
ordinary meshes or collection instances crosses the boundary. Matrices,
material order, random IDs and visibility always follow the main graph.
"""
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np


def selected(inst, obj):
    return (obj.type == "MESH" and any(m.type == "SUBSURF" for m in obj.modifiers)
            and (not inst.is_instance or (inst.parent and inst.parent.instance_type == "COLLECTION"
                 and inst.instance_object and inst.instance_object.original == obj.original)))


def slots(obj):
    return [s.material.name_full if s.material else None for s in obj.material_slots]


def lane_for(index, count):
    if count not in (1, 2) or index < 1:
        raise ValueError("invalid subdivision lane")
    return ((index - 1) // 2) % count


def isolated_scene(scene, lane, count):
    """A serial auxiliary graph containing only ordinary local modifiers.

    It never produces transforms or instances. Draws, object matrices and
    slot bindings still originate in the fully evaluated main graph.
    """
    import bpy
    from chart_stream import source_objects
    if scene.render.use_simplify or scene.render.use_motion_blur:
        raise ValueError("subdivision needs the original render graph")
    objects = {}
    for obj, _ in source_objects(scene):
        if obj.type != "MESH" or not any(m.type == "SUBSURF" for m in obj.modifiers):
            continue
        if (obj.is_instancer or obj.data.shape_keys or obj.data.animation_data
                or any(m.type not in {"SUBSURF", "SOLIDIFY"} for m in obj.modifiers)
                or obj.animation_data and (obj.animation_data.drivers or obj.animation_data.nla_tracks)):
            raise ValueError("subdivision depends on other scene state")
        if objects.setdefault(obj.name_full, obj) != obj:
            raise ValueError("ambiguous subdivision object")
    if not 1 <= len(objects) <= 4096:
        raise ValueError("unsupported subdivision count")
    aux = bpy.data.scenes.new("NB subdivision")
    aux.frame_current = scene.frame_current
    aux.frame_subframe = scene.frame_subframe
    camera = bpy.data.objects.new("NB view", bpy.data.cameras.new("NB view"))
    aux.collection.objects.link(camera)
    aux.camera = camera
    for index, obj in enumerate(objects.values(), 1):
        if lane_for(index, count) == lane:
            aux.collection.objects.link(obj)
    return aux, list(objects.values())


def _draws(dg, ordered, lane, count):
    if ordered is None:
        for inst in dg.object_instances:
            if inst.show_self and selected(inst, inst.object):
                yield inst.object
    else:
        for index, original in enumerate(ordered, 1):
            if lane_for(index, count) == lane:
                obj = original.evaluated_get(dg)
                if not obj.is_evaluated or obj.original != original:
                    raise ValueError("subdivision object missing from auxiliary graph")
                yield obj
            else:
                yield original


def export(dg, out, started, profile, lane, count, ordered=None):
    import bpy
    from bulk_mesh import Batch
    seen = {}
    before = time.perf_counter()
    path = out / f"subdiv{lane}.raw"
    with path.open("xb", buffering=0) as f, Batch(f, profile, bpy.app.version[:2] == (5, 3)
                                                 and sys.byteorder == "little") as batch:
        def store(a):
            if a is None:
                return None
            if f.write(a) != a.nbytes:
                raise OSError("incomplete subdivision record")
            return a.shape[0]

        for obj in _draws(dg, ordered, lane, count):
            name = obj.name_full
            if name in seen:
                if seen[name] is not None and seen[name] != obj.data.as_pointer():
                    raise ValueError("one subdivision ID resolved to multiple meshes")
                continue
            if lane_for(len(seen)+1, count) != lane:
                seen[name] = None
                continue
            mesh = obj.data
            seen[name] = mesh.as_pointer()
            if len(seen) > 4096:
                raise ValueError("subdivision mesh budget exceeded")
            rec = batch.get(mesh)
            if not rec:
                raise ValueError("empty subdivision output")
            offset = f.tell()
            arrays = [store(a) for a in rec[:4]]
            parts = [[slot, store(loops)] for slot, loops in rec[4]]
            colors = {}
            for layer in mesh.color_attributes:
                if layer.domain in ("CORNER", "POINT"):
                    data = np.empty(len(layer.data)*4, np.float32)
                    layer.data.foreach_get("color", data)
                    colors[layer.name] = [layer.domain, store(data.reshape(-1, 4))]
            if f.tell() > 512 << 20:
                raise ValueError("subdivision stream too large")
            row = dict(lane=lane, start=started, offset=offset, end=f.tell(), name=name, slots=slots(obj),
                       arrays=arrays, parts=parts, colors=colors)
            tmp = out / f"subdiv{lane}.tmp"
            tmp.write_text(json.dumps(row))
            os.replace(tmp, out / f"subdiv-{len(seen)}.ready")
    profile.update(subdivision_meshes=sum(v is not None for v in seen.values()), subdivision_bytes=path.stat().st_size,
                   subdivision_ms=1000*(time.perf_counter()-before),
                   ready_ms=(time.time_ns()-started)/1e6)
    return profile


def unpack(meta, buf, index):
    offset = 0

    def take(n, width, dtype=np.float32):
        nonlocal offset
        if n is None:
            return None
        if not 0 < n <= 18_000_000:
            raise ValueError("bad subdivision length")
        a = np.frombuffer(buf, dtype, n*width, offset).reshape(n, width)
        offset += a.nbytes
        return a

    count, nc, nn, nt = meta["arrays"]
    if nc != nn or nt not in (None, nc):
        raise ValueError("bad subdivision attribute length")
    if any(n is None for n in (count, nc, nn)):
        raise ValueError("subdivision attributes required")
    points = take(count, 3)
    corners = take(nc, 1, np.int32).ravel()
    normals, tex = take(nn, 3), take(nt, 2)
    parts = [(slot, take(n, 3, np.int32)) for slot, n in meta["parts"]]
    colors = {}
    for name, (domain, n) in meta["colors"].items():
        if domain not in ("POINT", "CORNER") or n != (nc if domain == "CORNER" else count):
            raise ValueError("bad color domain")
        colors[name] = SimpleNamespace(domain=domain, data=take(n, 4))
    if (offset != len(buf) or not parts or any(loops is None or slot < 0 for slot, loops in parts)
            or sum(len(loops) for _, loops in parts) > 6_000_000):
        raise ValueError("incomplete mesh record")
    return SimpleNamespace(record=(points, corners, normals, tex, parts), color_attributes=colors,
                           loop_triangles=range(sum(len(loops) for _, loops in parts)),
                           as_pointer=lambda: -index, slots=meta["slots"])


class Reader:
    def __init__(self, out, started, stats, count=1):
        self.out = out
        self.started = started
        self.stats = stats
        self.used = {}
        self.end = [0]*count
        stats.update(subdivision_wait_ms=0., subdivision_draws=0, subdivision_meshes=0)

    def get(self, obj):
        name = obj.name_full
        if name not in self.used:
            index = len(self.used)+1
            file = self.out / f"subdiv-{index}.ready"
            begin = time.perf_counter()
            while not file.exists():
                if time.perf_counter()-begin > 5 or (self.out / "subdiv.failed").exists():
                    raise ValueError("subdivision host did not produce a mesh")
                time.sleep(.00025)
            self.stats["subdivision_wait_ms"] += 1000*(time.perf_counter()-begin)
            meta = json.loads(file.read_text())
            lane = lane_for(index, len(self.end))
            offset = self.end[lane]
            if (meta["lane"] != lane or meta["name"] != name or meta["start"] != self.started or
                    meta["offset"] != offset or not offset < meta["end"] <= 512 << 20):
                raise ValueError("subdivision request or draw order changed")
            with (self.out / f"subdiv{lane}.raw").open("rb") as stream:
                stream.seek(offset)
                buf = stream.read(meta["end"]-offset)
                if len(buf) != meta["end"]-offset:
                    raise ValueError("short subdivision read")
            self.end[lane] = meta["end"]
            self.used[name] = unpack(meta, buf, index)
            self.stats["subdivision_meshes"] = index
        record = self.used[name]
        if slots(obj) != record.slots:
            raise ValueError("subdivision material slots changed")
        self.stats["subdivision_draws"] += 1
        return record
