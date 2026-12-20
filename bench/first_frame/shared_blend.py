"""Request-local source fanout. Never stores an evaluated Blender data block."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from pathlib import Path
import mmap
import os
from tempfile import NamedTemporaryFile
import time
import zlib


def _write(stream, block):
    begin = time.perf_counter_ns()
    if stream.write(block) != len(block):
        raise OSError("short Blender source write")
    return begin, time.perf_counter_ns()


def expand_native(src, dest, start):
    """Same single-member and exclusive publication contract as expand_once."""
    before = time.time_ns()
    library = Path(__file__).resolve().parents[2] / "target/release/libnbsource.dylib"
    stream = ct.CDLL(str(library)).nb_inflate_member
    stream.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_int, ct.POINTER(ct.c_uint64)]
    stream.restype = ct.c_int
    stats = (ct.c_uint64 * 4)()
    with src.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        if len(data) < 18 or data[:3] != b"\x1f\x8b\x08":
            raise ValueError("expected a gzip Blender source")
        size = int.from_bytes(data[-4:], "little")
        with NamedTemporaryFile(dir=dest.parent, buffering=0) as tmp:
            # The private map lives through the final write and CRC check.
            address = ct.addressof(ct.c_char.from_buffer(data))
            if stream(address, len(data), size, tmp.fileno(), stats) or os.fstat(tmp.fileno()).st_size != size:
                raise ValueError("invalid or unwritable Blender source")
            os.link(tmp.name, dest)
    decoded, written, overlap, blocks = stats
    return dict(begin_ms=(before-start)/1e6, inflate_ms=decoded/1e6, write_ms=written/1e6,
                overlap_ms=overlap/1e6, blocks=blocks, ready_ms=(time.time_ns()-start)/1e6, bytes=size)


def expand_once(src, dest, start):
    """Decode one gzip .blend, writing each block during the next inflate.

    Only publish a complete, validated file. Moving a file with relative
    dependencies can change Blender's resolution of // paths. The main host
    must also reject any unpacked dependencies.
    """
    before = time.time_ns()
    decoded = written = overlap = total = blocks = 0
    signature = b""
    last = None
    with src.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[:3] != b"\x1f\x8b\x08":
            raise ValueError("expected a gzip Blender source")
        size = int.from_bytes(data[-4:], "little")
        if not 12 <= size <= 512 << 20:
            raise ValueError("unexpected unpacked length")
        decoder = zlib.decompressobj(31)
        with NamedTemporaryFile(dir=dest.parent, buffering=0) as tmp:
            # At most one outstanding write and one newly decoded block.
            # zlib and write release the GIL. All intervals use one clock.
            with ThreadPoolExecutor(1, thread_name_prefix="nb-source") as writer:
                for offset in range(0, len(data), 1 << 20):
                    with memoryview(data)[offset:offset + (1 << 20)] as chunk:
                        pending = chunk
                        while pending:
                            if decoder.eof:
                                raise ValueError("trailing data after gzip member")
                            begin = time.perf_counter_ns()
                            raw = decoder.decompress(pending, min(4 << 20, size + 1 - total))
                            end = time.perf_counter_ns()
                            decoded += end-begin
                            pending = decoder.unconsumed_tail
                            total += len(raw)
                            if total > size or decoder.unused_data or (not raw and pending):
                                raise ValueError("invalid compressed Blender length")
                            if last is not None:
                                a, b = last.result()
                                written += b-a
                                overlap += max(0, min(b, end)-max(a, begin))
                                last = None
                            if raw:
                                if len(signature) < 7:
                                    signature += raw[:7-len(signature)]
                                last = writer.submit(_write, tmp, raw)
                                blocks += 1
                if last is not None:
                    a, b = last.result()
                    written += b-a
            # zlib verifies the gzip trailer including the CRC before eof.
            if not decoder.eof or total != size or signature != b"BLENDER":
                raise ValueError("expected a single complete compressed Blender file")
            os.link(tmp.name, dest)  # exclusive publication, never replace a sibling's input
    return dict(begin_ms=(before-start)/1e6, inflate_ms=decoded/1e6, write_ms=written/1e6,
                overlap_ms=overlap/1e6, blocks=blocks, ready_ms=(time.time_ns()-start)/1e6, bytes=size)


def _zstd():
    import ctypes.util
    name = ct.util.find_library("zstd")
    if not name:
        name = "/opt/homebrew/lib/libzstd.dylib"
    lib = ct.CDLL(name)
    for name in ("ZSTD_findFrameCompressedSize", "ZSTD_getFrameContentSize", "ZSTD_decompress"):
        fn = getattr(lib, name)
        fn.argtypes = [ct.c_void_p, ct.c_size_t] * (2 if name == "ZSTD_decompress" else 1)
        fn.restype = ct.c_uint64 if name == "ZSTD_getFrameContentSize" else ct.c_size_t
    return lib


def expand_zstd(src, dest, start):
    """Unpack independent, size-declared Blender frames once, in source order.

    One bounded staging buffer per thread. A failed frame never publishes
    its siblings. A new Blender Main must rebase external image paths before
    activating any graph or chart.
    """
    import threading
    before = time.time_ns()
    lib = _zstd()
    tls = threading.local()
    with src.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        if data[:4] != b"\x28\xb5\x2f\xfd" or len(data) > 512 << 20:
            raise ValueError("expected a bounded Blender Zstandard stream")
        base = ct.addressof(ct.c_char.from_buffer(data))
        encoded = size = 0
        chunks = []
        while encoded < len(data):
            remaining = len(data) - encoded
            length = lib.ZSTD_findFrameCompressedSize(base + encoded, remaining)
            if not 0 < length <= remaining:
                raise ValueError("invalid Zstandard frame boundary")
            count = lib.ZSTD_getFrameContentSize(base + encoded, length)
            if count > 16 << 20 or size + count > 512 << 20 or len(chunks) >= 8192:
                raise ValueError("unknown or excessive Zstandard output length")
            chunks.append((encoded, length, size, count))
            size += count
            encoded += length

        with NamedTemporaryFile(dir=dest.parent, buffering=0) as tmp:
            fd = tmp.fileno()

            def unpack(frame):
                offset, length, pos, count = frame
                if not hasattr(tls, "block") or len(tls.block) < count:
                    tls.block = ct.create_string_buffer(max(count, 2 << 20))
                if lib.ZSTD_decompress(tls.block, count, base+offset, length) != count:
                    raise ValueError("failed Zstandard expansion")
                if count and os.pwrite(fd, memoryview(tls.block)[:count], pos) != count:
                    raise OSError("short positional Blender write")

            with ThreadPoolExecutor(5, thread_name_prefix="nb-frame") as pool:
                list(pool.map(unpack, chunks))
            if size < 12 or os.fstat(fd).st_size != size or os.pread(fd, 7, 0) != b"BLENDER":
                raise ValueError("incomplete Blender file")
            os.link(tmp.name, dest)
    return dict(begin_ms=(before-start)/1e6, blocks=len(chunks), bytes=size,
                ready_ms=(time.time_ns()-start)/1e6)


def large_zstd(src):
    # Small projects can open directly in less time than starting the pool.
    if src.stat().st_size < 16 << 20:
        return False
    with src.open("rb") as f:
        return f.read(4) == b"\x28\xb5\x2f\xfd"
