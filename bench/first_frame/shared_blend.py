"""Request-local source fanout. Never stores an evaluated Blender data block."""
from concurrent.futures import ThreadPoolExecutor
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
