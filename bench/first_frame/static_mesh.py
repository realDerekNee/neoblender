"""Independent raw geometry for eligible local objects on the mesh host.

The main scene supplies visibility, transforms, slots and draw order. Only
the disposable factory host reads the unmodified Mesh IDs for these objects.
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


def eligible(obj):
    return (obj.type == "MESH" and not any(m.show_render for m in obj.modifiers)
            and not (obj.parent or obj.constraints or obj.animation_data or obj.rigid_body
                     or obj.data.shape_keys or obj.data.animation_data or obj.data.color_attributes
                     or obj.library or obj.data.library or obj.hide_render)
            and obj.instance_type == "NONE" and obj.visible_shadow and len(obj.data.polygons) > 16
            and obj.material_slots and all(s.material for s in obj.material_slots))


def detach(scene, group):
    # Only used after collection_mesh.plan has rejected all other kinds
    # of external object reads. Keep all modifier targets on the main graph.
    deps = {o.parent for o in scene.objects}
    deps.update(m.target for o in scene.objects for m in o.modifiers if m.type == "SHRINKWRAP")
    local = {o.name_full: o for o in scene.objects if eligible(o) and o not in deps and o not in group}
    for obj in local.values():
        if len(obj.users_collection) != 1:
            raise ValueError("ambiguous static draw order")
        obj.hide_render = True
    if not local:
        raise ValueError("no independent geometry")
    return local


def export(objects, job, started, version):
    from bulk_mesh import Batch
    folder = Path(job["out"])
    rows = {}
    stats = dict(triangulate_ms=0., write_ms=0.)
    with (folder/"static.raw").open("w+b") as f, Batch(
            f, stats, version[:2] == (5, 3) and sys.byteorder == "little") as batch:
        for obj in objects:
            if not eligible(obj):
                continue
            record = batch.get(obj.data)
            if not record:
                raise ValueError("missing static geometry")
            m = np.array(obj.matrix_basis, np.float32)
            rot = m[:3, :3]
            det = np.linalg.det(rot)
            if not np.isfinite(m).all() or abs(det) < 1.e-18:
                raise ValueError("invalid static transform")
            parts = []
            rows[obj.name_full] = dict(matrix=m.tolist(), parts=parts, offset=f.tell())
            for slot, loops in record[-1]:
                parts.append([slot, obj.material_slots[slot].material.name_full, len(loops)])
                batch.submit(record, loops, m, np.linalg.inv(rot), det < 0)
    stats.update(objects=len(rows), ready_ms=(time.time_ns()-started)/1e6)
    tmp = folder / "static.partial"
    tmp.write_text(json.dumps(dict(start=started, rows=rows, stages=stats), allow_nan=False))
    tmp.replace(folder / "static.json")


def import_rows(folder, started, objects, profile):
    before = time.perf_counter()
    path = folder / "static.json"
    while not path.exists():
        if time.perf_counter()-before > 10:
            raise TimeoutError("no static geometry")
        time.sleep(.001)
    data = json.loads(path.read_text())
    if data["start"] != started or not objects.keys() <= data["rows"].keys():
        raise ValueError("missing static geometry or wrong request")
    profile["static_wait_ms"] = 1000*(time.perf_counter()-before)
    profile["static_ready_ms"] = data["stages"]["ready_ms"]
    profile["static_objects"] = len(objects)
    rows = {}
    offset = 0
    for name, row in data["rows"].items():
        parts = row["parts"]
        if (not parts or row["offset"] != offset or
                any(type(n) is not int or n < 1 for _, _, n in parts)):
            raise ValueError("invalid static span")
        offset += sum(n for _, _, n in parts)*96
        if name not in objects:
            continue
        obj = objects[name]
        m = np.array(obj.matrix_basis, np.float32)
        if not np.array_equal(row["matrix"], m):
            raise ValueError("inconsistent transform")
        if any(type(s) is not int or not 0 <= s < len(obj.material_slots) or
               obj.material_slots[s].material.name_full != key for s, key, _ in parts):
            raise ValueError("inconsistent material assignment")
        rows[name] = obj, m, row["offset"], parts
    if offset > 6_000_000*96 or offset != (folder/"static.raw").stat().st_size:
        raise ValueError("invalid static geometry length")
    profile["static_triangles"] = sum(n for _, _, _, parts in rows.values() for _, _, n in parts)
    return rows


def copy_range(src, dst, offset, size):
    while size:
        chunk = os.pread(src, min(1 << 20, size), offset)
        if not chunk or dst.write(chunk) != len(chunk):
            raise ValueError("truncated static geometry")
        offset += len(chunk)
        size -= len(chunk)
