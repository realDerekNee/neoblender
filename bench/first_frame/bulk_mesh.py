"""Pack indexed, evaluated meshes during one read-only render graph callback.

The main Blender thread alone obtains the RNA arrays. Only flat numerical
spans, never Mesh, Object or RNA handles, are passed to the native helper.
A changed RNA layout falls back to foreach_get on that array. No pointer
or view is kept in a cache outside the render graph.
"""
import ctypes as ct
from functools import lru_cache
import mmap
from pathlib import Path
import time

import numpy as np


class Span(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("point", "corner", "normal", "uv", "tri")]
    _fields_ += [(name, ct.c_uint32) for name in ("points", "corners", "triangles", "first", "reverse")]
    _fields_ += [("world", ct.c_float * 12), ("inverse", ct.c_float * 9),
                 ("point_tail", ct.c_float * 9), ("normal_tail", ct.c_float * 9)]


@lru_cache(maxsize=1)
def library():
    path = Path(__file__).resolve().parents[2] / "target/release/libnbmesh.dylib"
    if not path.is_file():
        raise RuntimeError("run sh bench/first_frame/build_mesh.sh before --bulk-mesh")
    lib = ct.CDLL(str(path))
    lib.nb_mesh_size.restype = ct.c_size_t
    if lib.nb_mesh_size() != ct.sizeof(Span):
        raise RuntimeError("incompatible bulk mesh library")
    lib.nb_mesh_batch.argtypes = [ct.POINTER(Span), ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.nb_mesh_batch.restype = ct.c_int
    return lib


def borrowed(collection, field, width, dtype):
    """Accept only tightly packed, aligned primitive arrays with matching RNA values."""
    length = len(collection)
    if length < 3:
        return None
    stride = width * np.dtype(dtype).itemsize
    first = collection[0]
    addr = first.as_pointer()
    if not addr or addr % 4:
        return None
    last = collection[length-1]
    if (collection[1].as_pointer() != addr+stride
            or last.as_pointer() != addr+(length-1)*stride
            or collection[length//2].as_pointer() != addr+(length//2)*stride):
        return None
    raw = (ct.c_ubyte * (length*stride)).from_address(addr)
    values = np.frombuffer(raw, dtype=dtype).reshape(length, width)
    values.flags.writeable = False
    for obj, i in ((first, 0), (last, -1)):
        sample = getattr(obj, field)
        if width == 1:
            if sample != values[i, 0]:
                return None
        elif tuple(sample) != tuple(values[i]):
            return None
    return values


class Batch:
    def __init__(self, stream, profile, borrow=True, *, patch=False):
        self.patch = patch
        self.lib = library()
        self.stream = stream
        self.jobs = []
        self.cache = {}
        self.gray = {}
        self.borrow = borrow
        self.stats = profile
        profile.update(bulk_meshes=0, bulk_instances=0, bulk_triangles=0,
                       borrowed_bytes=0, copied_bytes=0, bulk_read_ms=0., bulk_expand_ms=0.)

    def array(self, coll, field, width, dtype=np.float32):
        values = borrowed(coll, field, width, dtype) if self.borrow else None
        if values is not None:
            self.stats["borrowed_bytes"] += values.nbytes
            return values
        values = np.empty(len(coll)*width, dtype)
        coll.foreach_get(field, values)
        self.stats["copied_bytes"] += values.nbytes
        return values.reshape(-1, width)

    def get(self, mesh):
        """Share index buffers, attributes and slot partition across instances."""
        t = time.perf_counter()
        key = mesh.as_pointer()
        self.stats["bulk_instances"] += 1
        if key in self.cache:
            return self.cache[key]
        start = time.perf_counter()
        mesh.calc_loop_triangles()
        tri = mesh.loop_triangles
        self.stats["triangulate_ms"] += 1000*(time.perf_counter()-start)
        if not len(tri):
            return None
        points = self.array(mesh.vertices, "co", 3)
        corner = self.array(mesh.loops, "vertex_index", 1, np.int32).ravel()
        normals = self.array(mesh.corner_normals, "vector", 3)
        uv = next((a for a in mesh.uv_layers if a.active_render), mesh.uv_layers.active)
        tex = self.array(uv.data, "uv", 2) if uv else None
        start = time.perf_counter()
        loops = self.array(tri, "loops", 3, np.int32)
        self.stats["triangulate_ms"] += 1000*(time.perf_counter()-start)
        face = mesh.attributes.get("material_index")
        if face is None:
            parts = [(0, loops)]
        else:
            # Read the native face-domain attribute, not a material lookup
            # per tessellated triangle. Group without changing triangle order.
            indices = self.array(face.data, "value", 1, np.int32).ravel()
            if len(indices) and indices.min() == indices.max():
                parts = [(int(indices[0]), loops)]
            else:
                ids = np.empty(len(tri), np.int32)
                tri.foreach_get("material_index", ids)
                parts = [(int(slot), loops[ids == slot]) for slot in np.unique(ids)]
        record = (points, corner, normals, tex, parts)
        self.cache[key] = record
        self.stats["bulk_meshes"] += 1
        self.stats["bulk_read_ms"] += 1000*(time.perf_counter()-t)
        return record

    def submit(self, record, loops, matrix, inverse, reverse, uv=None, *, positions=False):
        xyz, corner, normals, tex = record[:4]
        if uv is not None:
            tex = uv
        n = len(corner)
        base = self.stream.tell()
        if base % 96 or base//96 + len(loops) > 6_000_000:
            raise ValueError("invalid output range")
        # Native streaming retains every descriptor owner until the join.
        # Reuse only graph-local, immutable inputs. Custom UVs are per draw.
        cache = getattr(self, "templates", None) if uv is None else None
        key = id(record), id(loops)
        template = cache.get(key) if cache is not None else None
        if template is not None:
            desc = Span.from_buffer_copy(template)
            desc.first = base//96
            desc.reverse = int(reverse)
        else:
            for a, shape, dt in ((xyz, (len(xyz), 3), np.float32), (corner, (n,), np.int32),
                                 (normals, (n, 3), np.float32), (tex, (n, 2), np.float32),
                                 (loops, (len(loops), 3), np.int32)):
                if a is None:
                    continue
                if a.shape != shape or a.dtype != dt or not a.flags.c_contiguous or not a.flags.aligned:
                    raise ValueError("invalid indexed mesh span")
            desc = Span(xyz.ctypes.data, corner.ctypes.data, normals.ctypes.data,
                        tex.ctypes.data if tex is not None else None, loops.ctypes.data,
                        len(xyz), n, len(loops), base//96, int(reverse))
            if cache is not None:
                cache[key] = Span.from_buffer_copy(desc)
        desc.world[:] = matrix[:3].ravel().tolist()
        if not positions:
            desc.inverse[:] = inverse.ravel().tolist()
        # The bundled ARM64 BLAS may use different multiply-add rounding
        # on a final partial four-row tile. Use the original expression
        # with the original shape for those rows, including the 1-row case.
        if (left := len(xyz) % 4):
            tail = (xyz @ matrix[:3, :3].T)[-left:] + matrix[:3, 3]
            desc.point_tail[:3*left] = tail.ravel().tolist()
        if not positions:
            self.normal_tail(desc, normals, inverse)
        self.jobs.append((desc, record, loops, tex))
        self.stream.seek(base + len(loops)*96)
        self.stats["bulk_triangles"] += len(loops)

    @staticmethod
    def normal_tail(desc, normals, inverse):
        if (left := len(normals) % 4):
            tail = (normals @ inverse)[-left:]
            tail = tail / np.maximum(np.linalg.norm(tail, axis=-1, keepdims=True), 1.e-20)
            desc.normal_tail[:3*left] = tail.ravel().tolist()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        try:
            if kind is not None or not self.jobs:
                return
            start = time.perf_counter()
            size = self.stream.tell()
            self.stream.flush()
            self.stream.truncate(size)
            spans = (Span * len(self.jobs))(*(job[0] for job in self.jobs))
            if self.patch and size <= 65536 * 96:
                # Avoid dirty mmap teardown and libdispatch startup on a
                # one-object patch. Only dense intervals can use this path.
                buf = np.empty(size, np.uint8)
                expand = self.lib.nb_mesh_stream
                expand.argtypes = [ct.POINTER(Span), ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
                expand.restype = ct.c_int
                status = expand(spans, len(spans), buf.ctypes.data, size//96, 0)
                if not status:
                    self.stream.seek(0)
                    if self.stream.write(buf) != size:
                        raise OSError("incomplete mesh update")
                    self.stream.flush()
            else:
                with mmap.mmap(self.stream.fileno(), size, access=mmap.ACCESS_WRITE) as out:
                    ptr = ct.addressof(ct.c_char.from_buffer(out))
                    status = self.lib.nb_mesh_batch(spans, len(spans), ptr, size//96)
            if status:
                raise ValueError(f"invalid mesh data, batch rejected ({status})")
            elapsed = (time.perf_counter()-start)*1000
            self.stats["bulk_expand_ms"] = elapsed
            self.stats["write_ms"] += elapsed
        finally:
            self.cache.clear()
            self.gray.clear()
            self.jobs.clear()
