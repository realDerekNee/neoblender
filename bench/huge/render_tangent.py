"""Blender MikkTSpace on evaluated render triangles.

The exact same routine is used in the foreground and in optional hosts.
Never pass a Blender object between processes. Each worker owns its temp mesh.
"""

import time
import numpy as np


def data(items, field, n=1, dtype=np.float32):
    a = np.empty(len(items) * n, dtype=dtype)
    items.foreach_get(field, a)
    return a.reshape(-1, n)


def spherical_uv(p):
    """Cycles map_to_sphere on object-space vertices, including poles and the origin."""
    x, y, z = p.T
    radius = np.sqrt(x * x + y * y + z * z)
    cosine = np.divide(z, radius, out=np.zeros_like(z), where=radius > 0)
    u = np.where((x == 0) & (y == 0), 0, 0.5 - np.arctan2(x, y) / (2 * np.pi))
    v = np.where(radius > 0, 1 - np.arccos(np.clip(cosine, -1, 1)) / np.pi, 0)
    return np.column_stack((u, v))


def spherical_tangents(p, cn, normals, groups):
    """Build one frame across material slots, retaining each triangle corner."""
    loops = np.concatenate([ls.ravel() for _, ls in groups])
    vertices = cn[loops]
    frame = mikk_on_render_triangles(p, vertices, normals[loops], spherical_uv(p)[vertices])
    ends = np.cumsum([ls.size for _, ls in groups])
    return np.split(frame, ends[:-1])


def mikk_on_render_triangles(p, vertex_ids, normals, tex):
    """Mikk on Blender's own evaluated loop triangles.
    Only the tangent input is expanded. The exported geometry stays untouched.
    """
    import bpy

    temp = bpy.data.meshes.new("NB evaluated tangent inputs")
    try:
        n = len(vertex_ids)
        temp.vertices.add(len(p))
        temp.vertices.foreach_set("co", p.ravel())
        temp.loops.add(n)
        temp.loops.foreach_set(
            "vertex_index", vertex_ids.astype(np.int32, copy=False).ravel()
        )
        temp.polygons.add(n // 3)
        temp.polygons.foreach_set("loop_start", np.arange(0, n, 3, dtype=np.int32))
        temp.polygons.foreach_set("use_smooth", np.ones(n // 3, dtype=bool))
        temp.update(calc_edges=True)
        layer = temp.uv_layers.new(name="render map", do_init=False)
        layer.data.foreach_set("uv", tex.ravel())
        temp.normals_split_custom_set(normals)
        temp.calc_tangents(uvmap=layer.name)
        return np.column_stack(
            (data(temp.loops, "tangent", 3), data(temp.loops, "bitangent_sign"))
        )
    finally:
        bpy.data.meshes.remove(temp)


def submit(root, index, p, vertex_ids, normals, tex):
    # Contiguous buffers only. Publish a task after all inputs are closed.
    for label, array in zip(
        ("v", "i", "n", "uv"), (p, vertex_ids, normals, tex), strict=True
    ):
        with (root / f"{index}-{label}.npy").open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
    (root / f"{index}.task").touch(exist_ok=False)


def serve(root, output):
    start = time.monotonic()
    elapsed = 0.0
    count = 0
    details = []
    while True:
        closed = (root / "end").exists()
        jobs = sorted(root.glob("*.task"))
        for job in jobs:
            t = time.monotonic()
            index = int(job.stem)
            arrays = [
                np.load(root / f"{index}-{name}.npy", allow_pickle=False)
                for name in ("v", "i", "n", "uv")
            ]
            # normals_split_custom_set iterates rows through RNA. A memmap
            # builds a Python memmap view for every corner. Keep base ndarrays.
            result = mikk_on_render_triangles(*arrays)
            if result.shape != (arrays[1].size, 4) or not np.isfinite(result).all():
                raise ValueError("invalid tangent output")
            with (output / f"attr{index}.rgba").open("xb") as f:
                result.astype("<f4", copy=False).tofile(f)
            del arrays
            for name in ("v", "i", "n", "uv"):
                (root / f"{index}-{name}.npy").unlink()
            job.rename(job.with_suffix(".complete"))
            count += 1
            duration = time.monotonic() - t
            elapsed += duration
            details.append(dict(index=index, corners=len(result), ms=1000 * duration))
        if closed:
            return dict(jobs=count, ms=1000 * elapsed, details=details)
        if time.monotonic() - start > 105:
            raise TimeoutError("unfinished tangent export")
        if not jobs:
            time.sleep(0.003)
