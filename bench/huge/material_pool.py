"""Local material workers for a single empty first-open directory.

Only byte images with verified packed inputs can be supplied by a worker.
The render graph still defines every binding, offset and node program.
"""

import io
import json
import os
import struct
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parent / "first_frame"))
from export_cache import AtlasWriter, image_digest, png_layout
from material_ids import load_materials


def wait(paths, seconds=100):
    end = time.monotonic() + seconds
    for path in paths:
        while not path.is_file():
            if time.monotonic() > end:
                raise TimeoutError(path)
            time.sleep(0.003)


def stream_key(version, digest, fmt, shape, im):
    return json.dumps(
        [
            version,
            digest,
            fmt,
            *shape[:2],
            im.colorspace_settings.name,
            im.alpha_mode,
            not shape[2],
        ]
    )


def packed(im):
    if im.source == "FILE" and not im.is_dirty and len(im.packed_files) == 1:
        return im.packed_file.data
    return None


def layout_hint(payload):
    if not payload:
        return None
    size = png_layout(payload)
    if size:
        return "PNG", size
    # Preserve the floating-point Blender decoder for 16-bit PNGs.
    # A header is a prediction only. The worker verifies the real layout.
    if (
        len(payload) >= 33
        and payload[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        and payload[24] == 16
        and payload[25] in (0, 2, 6)
    ):
        return "PNG", (*struct.unpack(">II", payload[16:24]), True)
    if payload[:3] == b"\xff\xd8\xff":
        from PIL import Image

        with Image.open(io.BytesIO(payload), formats=["JPEG"]) as image:
            if image.mode in ("RGB", "L") and not image.getexif().get(274):
                return "JPEG", (*image.size, False)
    return None


def worker(job, lane):
    import bpy

    if bpy.data.filepath or not 0 <= lane < job["workers"] <= 3:
        raise ValueError("material workers require an unused factory host")
    sys.path.append(job["pillow"])
    root = Path(job["out"])
    tmp = root / f"worker-{lane}"
    tmp.mkdir()
    (tmp / "ready").touch(exist_ok=False)
    wait([root / "begin"])
    t = time.perf_counter()
    count = load_materials(bpy, job["blend"])
    if bpy.app.autoexec_fail:
        raise RuntimeError("unexpected script in project")
    opened = time.perf_counter()
    version = bpy.app.build_hash.decode()
    writer = AtlasWriter(tmp, version)
    seen = set()
    for im in bpy.data.images:
        payload = packed(im)
        if not payload:
            continue
        digest = image_digest(payload)
        if int(digest[:8], 16) % job["workers"] != lane:
            continue
        hint = layout_hint(payload)
        if not hint:
            continue
        fmt, shape = hint
        key = stream_key(version, digest, fmt, shape, im)
        if key in seen:
            continue
        w, h, floating = writer.layout(im)
        if tuple(shape) != (w, h, floating) or fmt != (
            "PNG" if writer.headers[im.as_pointer()][1] else im.file_format
        ):
            raise ValueError("invalid packed image prediction")
        if (
            max(w, h) > 4096
            or writer.written + (16 if floating else 4) * w * h > 5 << 30
        ):
            raise ValueError("worker atlas too large")
        writer.store(
            im,
            im.colorspace_settings.name,
            w,
            h,
            not floating,
            w * h if floating else (w * h + 3) // 4,
            len(seen),
            payload=(payload, digest),
        )
        seen.add(key)
    stats = writer.finish()
    if writer.index.keys() != seen:
        raise RuntimeError("incomplete image inventory")
    loaded = time.perf_counter()
    from render_tangent import serve

    tangents = serve(tmp, root)
    result = {
        "tangents": tangents,
        "loaded_ms": 1000 * (loaded - t),
        "materials": count,
        "open_ms": 1000 * (opened - t),
        "atlas": stats,
        "elapsed_ms": 1000 * (time.perf_counter() - t),
    }
    (tmp / "summary").write_text(json.dumps(result))
    os.rename(tmp / "summary", tmp / "done")


class WorkerAtlas(AtlasWriter):
    async_raw = True

    def __init__(self, dest, version, lanes):
        super().__init__(dest, version)
        self.lanes = lanes
        self.hints = {}
        self.expected = []
        self.imported = self.linked = self.wait_ms = 0

    def layout(self, im):
        addr = im.as_pointer()
        if addr not in self.hints:
            payload = packed(im)
            answer = layout_hint(payload)
            if answer:
                fmt, shape = answer
                digest = image_digest(payload)
                self.hints[addr] = (
                    shape,
                    stream_key(self.version, digest, fmt, shape, im),
                )
            else:
                self.hints[addr] = None
        item = self.hints[addr]
        return item[0] if item else super().layout(im)

    def store(self, im, space, w, h, packed, count, index):
        item = self.hints[im.as_pointer()]
        if not item:
            return super().store(im, space, w, h, packed, count, index)
        shape, key = item
        if shape != (w, h, not packed) or space != im.colorspace_settings.name:
            raise ValueError("image layout mismatch")
        self.expected.append((key, 16 * count, index))
        self.index[key] = index

    def finish(self):
        t = time.perf_counter()
        roots = [self.path / f"worker-{n}" for n in range(self.lanes)]
        for path in roots:
            (path / "end").touch(exist_ok=False)
        wait([p / "done" for p in roots])
        self.wait_ms = 1000 * (time.perf_counter() - t)
        files = {}
        for path in roots:
            for key, value in json.loads((path / "images.json").read_text()).items():
                if key in files or type(value) is not int or value < 0:
                    raise ValueError("ambiguous worker result")
                files[key] = path / f"node{value}.rgba"
        for key, size, index in self.expected:
            source = files[key]
            if source.is_symlink() or source.stat().st_size != size:
                raise ValueError("bad worker image")
            os.link(source, self.path / f"node{index}.rgba")
            self.linked += size
            self.imported += 1
        return dict(
            super().finish(),
            workers=[json.loads((p / "done").read_text()) for p in roots],
        )


if __name__ == "__main__":
    worker(json.loads(sys.argv[-1]), int(sys.argv[-2]))
