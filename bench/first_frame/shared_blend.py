"""Request-local source fanout. Never stores an evaluated Blender data block."""
import mmap
import time
import zlib


def expand_once(src, dest, start):
    """Expand one self-contained gzip .blend after the user's file request.

    Moving a file with relative dependencies can change Blender's resolution
    of // paths. The main host must also reject any unpacked dependencies.
    """
    before = time.time_ns()
    with src.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[:3] != b"\x1f\x8b\x08":
            raise ValueError("expected a gzip Blender source")
        size = int.from_bytes(data[-4:], "little")
        if not 12 <= size <= 512 << 20:
            raise ValueError("unexpected unpacked length")
        decoder = zlib.decompressobj(31)
        raw = decoder.decompress(data, size + 1)
        # zlib verifies the gzip trailer, including the CRC, before eof.
        if (not decoder.eof or decoder.unused_data or len(raw) != size
                or not raw.startswith(b"BLENDER")):
            raise ValueError("expected a single complete compressed Blender file")
        decoded = time.time_ns()
        with dest.open("xb") as stream:
            stream.write(raw)
    return dict(begin_ms=(before-start)/1e6, inflate_ms=(decoded-before)/1e6,
                ready_ms=(time.time_ns()-start)/1e6, bytes=size)
