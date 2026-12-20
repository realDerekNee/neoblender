"""Publish a position-only stream before exporting shading corners.

One graph owns all RNA. Workers only touch immutable numerical spans, writing
disjoint byte ranges with pwrite. A join precedes each publication and also
precedes leaving the graph on cancellation.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import io
import os
import time

import numpy as np

from bulk_mesh import Batch, Span


def put(fd, data, offset):
    buf = memoryview(data).cast("B")
    while buf:
        n = os.pwrite(fd, buf, offset)
        if n <= 0:
            raise IOError("short mesh stream write")
        buf = buf[n:]
        offset += n


def expand(lib, fd, jobs, positions):
    first = jobs[0][0].first
    spans = (Span * len(jobs))(*(job[0] for job in jobs))
    n = 0
    for span, job in zip(spans, jobs):
        if len(job) == 5:
            # The full matrix shape matters for BLAS rounding, even if the
            # native SIMD loop only needs a few rows. Compute on this worker.
            Batch.normal_tail(span, job[1][2], job[4])
        span.first -= first
        n += span.triangles
    fields = 9 if positions else 24
    out = np.empty((n, fields), np.float32)
    status = lib.nb_mesh_stream(spans, len(spans), out.ctypes.data, n, positions)
    if status:
        raise ValueError(f"invalid streamed mesh ({status})")
    put(fd, out, first * fields * 4)


def extract(path, offset, count, fd, first, corners=None):
    # A static block also occupies a real span in the main corner stream.
    # Reuse these reads instead of serially copying the entire source again.
    if corners:
        dst, pos = corners
    with path.open("rb") as f:
        f.seek(offset)
        while count:
            n = min(32768, count)
            buf = f.read(n*96)
            if corners:
                put(dst, buf, pos)
                pos += len(buf)
            points = np.frombuffer(buf, "<f4").reshape(n, 3, 8)[:, :, :3]
            put(fd, np.ascontiguousarray(points), first*36)
            count -= n
            first += n


class Stream(Batch):
    def __init__(self, stream, profile, borrow):
        super().__init__(stream, profile, borrow)
        self.lib.nb_mesh_stream.argtypes = [ct.POINTER(Span), ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
        self.lib.nb_mesh_stream.restype = ct.c_int
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="nb-mesh")
        self.futures = []
        self.fd = stream.fileno()
        self.positions = False
        self.held = []
        self.prepared = deque()
        self.static_spans = {}

    def flush(self):
        if self.jobs:
            self.futures.append(self.pool.submit(expand, self.lib, self.fd, self.jobs, self.positions))
            self.jobs = []

    def join(self):
        self.flush()
        for task in self.futures:
            task.result()
        self.stats["position_tasks" if self.positions else "corner_tasks"] = len(self.futures)
        self.futures.clear()

    def submit(self, record, loops, matrix, inverse, reverse, uv=None):
        if self.jobs:
            prev = self.jobs[-1][0]
            if prev.first + prev.triangles != self.stream.tell()//96:
                self.flush()
        prior = self.prepared.popleft() if not self.positions and self.prepared else None
        if (prior and prior[1] is record and prior[2] is loops and uv is None
                and prior[0].reverse == int(reverse) and prior[4] == matrix.tobytes()):
            # All position jobs have joined. Reuse their validated numerical
            # pointers and rounded point tails only for the very same draw.
            desc = prior[0]
            start = self.stream.tell()
            if start % 96 or start//96 + len(loops) > 6_000_000:
                raise ValueError("invalid corner output range")
            desc.first = start//96
            desc.inverse[:] = inverse.ravel().tolist()
            self.jobs.append((desc, record, loops, prior[3], inverse))
            self.stream.seek(start + len(loops)*96)
            self.stats["bulk_triangles"] += len(loops)
            self.stats["reused_spans"] += 1
        else:
            super().submit(record, loops, matrix, inverse, reverse, uv, positions=self.positions)
            if self.positions:
                self.prepared.append((*self.jobs[-1], matrix.tobytes()))
        desc = self.jobs[-1][0]
        if len(self.jobs) >= 32 or desc.first + desc.triangles - self.jobs[0][0].first >= 16384:
            self.flush()

    def accept_static(self, name, offset, count):
        start = self.stream.tell()
        if self.static_spans.pop(name) != (start, offset, count):
            raise ValueError("static draw order changed after position handoff")
        self.stream.seek(start + count*96)

    def copy_positions(self, path, offset, count, corners=None):
        self.flush()
        first = self.stream.tell()//96
        if first + count > 6_000_000:
            raise ValueError("position count exceeds scene budget")
        self.futures.append(self.pool.submit(extract, path, offset, count, self.fd, first, corners))
        self.stream.seek((first+count)*96)

    def mesh(self, obj):
        if obj.type == "MESH":
            return obj.data
        # Hold evaluated geometry (not a temporary to_mesh allocation)
        # through both passes. The callback never edits the graph.
        geometry = obj.evaluated_geometry()
        self.held.append(geometry)
        return geometry.mesh

    def front(self, folder, graph, split, rows, started):
        begin = time.perf_counter()
        saved = self.stream
        self.positions = True
        self.stream = io.BytesIO()  # logical offset in 96-byte corner records
        with (folder / "positions.raw").open("wb") as raw:
            self.fd = raw.fileno()
            try:
                group = {}
                draw = []
                if split:
                    import collection_mesh
                    objects = split[0]
                    blocks = [[o.material_slots[0].material.name_full, 0] for o in objects]
                    collection_mesh.insert(folder, started, objects, blocks, self.stats)
                    offset = 0
                    for obj, (_, n) in zip(objects, blocks):
                        group[obj.name_full] = offset, n
                        offset += n*96

                external = 0

                def splice():
                    nonlocal external
                    if not split:
                        return
                    for name in split[2][len(draw):]:
                        if name in group:
                            self.copy_positions(folder/"collection.raw", *group[name])
                            # A contiguous collection is read directly by
                            # Rust, so it has no storage in geometry.bin.
                            external += group[name][1]*96
                        elif name in rows:
                            _, _, offset, parts = rows[name]
                            start = self.stream.tell()-external
                            n = sum(p[2] for p in parts)
                            self.static_spans[name] = (start, offset, n)
                            self.copy_positions(folder/"static.raw", offset, n, (saved.fileno(), start))
                        else:
                            break
                        draw.append(name)

                for instance in graph.object_instances:
                    obj = instance.object
                    if not instance.show_self or obj.type not in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
                        continue
                    if (not obj.visible_shadow and (not obj.visible_camera or not obj.visible_diffuse)
                            and not (not obj.visible_diffuse and not obj.visible_transmission
                                     and obj.visible_camera and obj.visible_glossy)):
                        continue
                    splice()
                    mesh = self.mesh(obj)
                    record = self.get(mesh) if mesh else None
                    if record is None:
                        continue
                    matrix = np.array(instance.matrix_world, np.float32)
                    det = np.linalg.det(matrix[:3, :3])
                    if abs(det) < 1.e-18:
                        continue
                    draw.append(obj.name_full)
                    for _, loops in record[-1]:
                        self.submit(record, loops, matrix, None, det < 0)
                splice()
                if split and draw != split[2]:
                    raise ValueError("unexpected position draw order")
                self.join()
                if raw.seek(0, 2) != self.stream.tell()//96*36:
                    raise ValueError("truncated position stream")
            finally:
                if self.futures:
                    self.pool.shutdown(wait=True)
                self.positions = False
                self.stream = saved
                self.fd = saved.fileno()
        self.stats.update(position_ms=(time.perf_counter()-begin)*1000, bulk_instances=0, bulk_triangles=0, reused_spans=0)
        print("POSITIONS_READY", flush=True)

    def __exit__(self, kind, value, tb):
        try:
            if kind is None:
                begin = time.perf_counter()
                self.join()
                self.stream.flush()
                if self.static_spans or os.fstat(self.fd).st_size != self.stream.tell():
                    raise ValueError("truncated streamed mesh")
                self.stats["bulk_expand_ms"] = (time.perf_counter()-begin)*1000
                self.stats["write_ms"] += self.stats["bulk_expand_ms"]
        finally:
            self.pool.shutdown(wait=True)
            self.cache.clear()
            self.jobs.clear()
            self.gray.clear()
            self.held.clear()
            self.prepared.clear()
