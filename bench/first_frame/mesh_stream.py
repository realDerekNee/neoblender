"""Publish a position-only stream before shading corners are complete.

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
    begin = time.perf_counter()
    first = jobs[0][0].first
    spans = (Span * len(jobs))(*(job[0] for job in jobs))
    n = 0
    for span, job in zip(spans, jobs):
        if not positions and len(job) == 5:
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
    packed = time.perf_counter()
    put(fd, out, first * fields * 4)
    return (packed-begin)*1000, (time.perf_counter()-packed)*1000


def extract(path, offset, count, fd, first):
    packed = written = 0.
    with path.open("rb") as f:
        f.seek(offset)
        while count:
            begin = time.perf_counter()
            n = min(32768, count)
            buf = f.read(n*96)
            points = np.frombuffer(buf, "<f4").reshape(n, 3, 8)[:, :, :3]
            buf = np.ascontiguousarray(points)
            ready = time.perf_counter()
            put(fd, buf, first*36)
            packed += (ready-begin)*1000
            written += (time.perf_counter()-ready)*1000
            count -= n
            first += n
    return packed, written


class Stream(Batch):
    MAX_PENDING_TRIANGLES = 750_000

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
        self.pending = deque()
        self.backlog = 0
        self.ahead = []
        self.raw = None
        self.native = None

    def native_lanes(self):
        """Four libdispatch lanes, joined before leaving the render graph."""
        lib = self.lib
        lib.nb_stream_create.argtypes = []
        lib.nb_stream_create.restype = ct.c_void_p
        lib.nb_stream_submit.argtypes = [ct.c_void_p, ct.POINTER(Span), ct.c_size_t, ct.c_int, ct.c_int]
        lib.nb_stream_submit.restype = ct.c_int
        lib.nb_stream_ready.argtypes = [ct.c_void_p]
        lib.nb_stream_ready.restype = ct.c_int
        self.prefixes = deque()
        self.published = self.tickets = 0
        lib.nb_stream_join.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_uint64)]
        lib.nb_stream_join.restype = ct.c_int
        lib.nb_stream_destroy.argtypes = [ct.c_void_p]
        lib.nb_stream_destroy.restype = None
        self.native = lib.nb_stream_create()
        if not self.native:
            raise MemoryError("mesh worker queue")
        self.transforms = {}
        self.templates = {}
        self.tails = {}
        self.stats.update(transform_ms=0., submit_ms=0., draw_material_ms=0., native_stream=True)

    def transform(self, matrix):
        rot = matrix[:3, :3]
        key = rot.tobytes()
        item = self.transforms.get(key)
        if item is None:
            det = np.linalg.det(rot)
            item = det, None if abs(det) < 1.e-18 else np.linalg.inv(rot)
            self.transforms[key] = item
        return item

    def enqueue_native(self, jobs):
        # A borrowed pointer and any custom UV arrays must outlive *both*
        # stages, including an exception halfway through submitting a job.
        self.held.append(jobs)
        for desc, record, _, _, inv in jobs:
            if desc.corners % 4:
                key = (id(record), inv.tobytes())
                tail = self.tails.get(key)
                if tail is None:
                    Batch.normal_tail(desc, record[2], inv)
                    self.tails[key] = desc.normal_tail[:]
                else:
                    desc.normal_tail[:] = tail
        spans = (Span * len(jobs))(*(job[0] for job in jobs))
        if len(jobs) == 1 and spans[0].triangles > 65536:
            base = Span.from_buffer_copy(spans[0])
            for start in range(0, base.triangles, 32768):
                spans[0].first = base.first + start
                spans[0].tri = base.tri + start * 12
                spans[0].triangles = min(32768, base.triangles - start)
                self.send(spans)
        else:
            self.send(spans)

    def send(self, spans):
        code = self.lib.nb_stream_submit(self.native, spans, len(spans), self.fd, self.stream.fileno())
        if code:
            raise ValueError(f"invalid native stream submission ({code})")

        self.tickets += 1
        end = spans[-1].first + spans[-1].triangles
        self.prefixes.append((self.tickets, end))
        ready = self.lib.nb_stream_ready(self.native)
        if ready < 0:
            raise ValueError(f"native stream failed ({ready})")
        while self.prefixes and self.prefixes[0][0] <= ready:
            _, end = self.prefixes.popleft()
            if end - self.published >= 98304:
                self.published = end
                self.stats["prefix_triangles"] = end
                print("MESH_PREFIX", end, flush=True)

    def drain(self, stage):
        start = time.perf_counter()
        data = (ct.c_uint64 * 3)()
        code = self.lib.nb_stream_join(self.native, stage, data)
        if code:
            raise ValueError(f"native stream failed ({code})")
        key = ("position", "corner")[stage]
        self.stats[key + "_join_ms"] = (time.perf_counter()-start)*1000
        self.stats[key + "_pack_sum_ms"] = data[0]/1.e6
        self.stats[key + "_write_sum_ms"] = data[1]/1.e6
        self.stats[key + "_tasks"] = data[2]

    def single_pass(self, folder):
        """One graph walk when no split host changes the physical file layout."""
        self.raw = (folder / "positions.raw").open("wb")
        self.positions = True
        self.fd = self.raw.fileno()
        self.started = time.perf_counter()

    def publish_positions(self):
        self.join()
        if os.fstat(self.fd).st_size != self.stream.tell()//96*36:
            raise ValueError("truncated position stream")
        self.stats.update(position_ms=(time.perf_counter()-self.started)*1000, single_pass=True)
        print("POSITIONS_READY", flush=True)
        # Release deferred shading batches in draw order. Each worker writes
        # its own range while Metal consumes the now immutable positions.
        self.positions = False
        self.fd = self.stream.fileno()
        self.futures.extend(self.ahead)
        self.ahead.clear()
        for batch in self.pending:
            self.enqueue(batch, self.fd, False)
        self.pending.clear()

    def enqueue(self, jobs, fd, positions):
        # A single large draw should keep several workers busy. Slice only
        # the ordered triangle index array. Mesh and attribute bases stay put.
        if len(jobs) != 1 or jobs[0][0].triangles <= 65536:
            self.futures.append(self.pool.submit(expand, self.lib, fd, jobs, positions))
            return
        job = jobs[0]
        base = Span.from_buffer_copy(job[0])
        if not positions and len(job) == 5:
            Batch.normal_tail(base, job[1][2], job[4])
        for start in range(0, base.triangles, 32768):
            part = Span.from_buffer_copy(base)
            part.first += start
            part.tri += start * 12
            part.triangles = min(32768, base.triangles - start)
            # These references keep all pointer owners alive through the join.
            batch = [(part, *job[1:4])]
            self.futures.append(self.pool.submit(expand, self.lib, fd, batch, positions))

    def flush(self):
        if self.jobs:
            if self.native:
                self.enqueue_native(self.jobs)
                self.jobs = []
                return
            self.enqueue(self.jobs, self.fd, self.positions)
            if self.raw is not None:
                self.pending.append(self.jobs)
                # Stream completed object batches during RNA traversal. Keep
                # a bounded tail to avoid starving positions on the same pool.
                self.backlog += sum(job[0].triangles for job in self.jobs)
                while self.backlog > self.MAX_PENDING_TRIANGLES:
                    batch = self.pending.popleft()
                    self.backlog -= sum(job[0].triangles for job in batch)
                    self.ahead.append(self.pool.submit(expand, self.lib, self.stream.fileno(), batch, False))
            self.jobs = []

    def join(self):
        self.flush()
        if self.native:
            self.drain(int(not self.positions))
            self.stats["rotations"] = len(self.transforms)
            return
        times = [task.result() for task in self.futures]
        prefix = "position" if self.positions else "corner"
        self.stats[prefix + "_tasks"] = len(times)
        for i, name in enumerate(("pack", "write")):
            values = [item[i] for item in times]
            self.stats[f"{prefix}_{name}_sum_ms"] = sum(values)
            self.stats[f"{prefix}_{name}_max_ms"] = max(values, default=0.)
        self.futures.clear()

    def submit(self, record, loops, matrix, inverse, reverse, uv=None):
        if self.jobs and len(loops) > 65536:
            self.flush()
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
            if self.raw is not None:
                desc = self.jobs[-1][0]
                desc.inverse[:] = inverse.ravel().tolist()
                self.jobs[-1] = (*self.jobs[-1], inverse)
            elif self.positions:
                self.prepared.append((*self.jobs[-1], matrix.tobytes()))
        desc = self.jobs[-1][0]
        if len(self.jobs) >= 32 or desc.first + desc.triangles - self.jobs[0][0].first >= 16384:
            self.flush()

    def copy_positions(self, path, offset, count):
        self.flush()
        first = self.stream.tell()//96
        if first + count > 6_000_000:
            raise ValueError("position count exceeds scene budget")
        self.futures.append(self.pool.submit(extract, path, offset, count, self.fd, first))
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

                def splice():
                    if not split:
                        return
                    for name in split[2][len(draw):]:
                        if name in group:
                            self.copy_positions(folder/"collection.raw", *group[name])
                        elif name in rows:
                            _, _, offset, parts = rows[name]
                            self.copy_positions(folder/"static.raw", offset, sum(p[2] for p in parts))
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
                if self.raw is not None:
                    self.publish_positions()
                begin = time.perf_counter()
                self.join()
                self.stream.flush()
                if os.fstat(self.fd).st_size != self.stream.tell():
                    raise ValueError("truncated streamed mesh")
                self.stats["bulk_expand_ms"] = (time.perf_counter()-begin)*1000
                self.stats["write_ms"] += self.stats["bulk_expand_ms"]
        finally:
            if self.native:
                self.lib.nb_stream_destroy(self.native)
                self.native = None
                self.transforms.clear()
                self.templates.clear()
                self.tails.clear()
            self.pool.shutdown(wait=True)
            if self.raw is not None:
                self.raw.close()
            self.pending.clear()
            self.ahead.clear()
            self.cache.clear()
            self.jobs.clear()
            self.gray.clear()
            self.held.clear()
            self.prepared.clear()
