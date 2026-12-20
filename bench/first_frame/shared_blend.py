"""Request-local source fanout. Never stores an evaluated Blender data block."""
import ctypes as ct
import mmap
import time
import zlib


def mapped(data, dest, size):
    """Fill the exclusive, request-local file directly. Start no readers until success."""
    from bulk_mesh import library
    native = library().nb_scene_inflate
    native.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    native.restype = ct.c_int
    stream = dest.open("x+b")
    try:
        with stream:
            stream.truncate(size)
            with mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_WRITE) as out:
                src = ct.addressof(ct.c_char.from_buffer(data))
                dst = ct.addressof(ct.c_char.from_buffer(out))
                if native(src, len(data), dst, size) or out[:7] != b"BLENDER":
                    raise ValueError("expected a single complete compressed Blender file")
                return time.time_ns()
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


def expand_once(src, dest, start, *, direct=False):
    """Expand one self-contained gzip .blend after the user's file request.

    Moving a file with relative dependencies can change Blender's resolution
    of // paths. The main host must also reject any unpacked dependencies.
    """
    before = time.time_ns()
    access = mmap.ACCESS_COPY if direct else mmap.ACCESS_READ
    with src.open("rb") as f, mmap.mmap(f.fileno(), 0, access=access) as data:
        if data[:3] != b"\x1f\x8b\x08":
            raise ValueError("expected a gzip Blender source")
        size = int.from_bytes(data[-4:], "little")
        if not 12 <= size <= 512 << 20:
            raise ValueError("unexpected unpacked length")
        if direct:
            decoded = mapped(data, dest, size)
        else:
            decoder = zlib.decompressobj(31)
            raw = decoder.decompress(data, size + 1)
            # zlib verifies the gzip trailer, including the CRC, before eof.
            if (not decoder.eof or decoder.unused_data or len(raw) != size
                    or not raw.startswith(b"BLENDER")):
                raise ValueError("expected a single complete compressed Blender file")
            decoded = time.time_ns()
            with dest.open("xb") as stream:
                stream.write(raw)
    return dict(direct=direct, begin_ms=(before-start)/1e6, inflate_ms=(decoded-before)/1e6,
                ready_ms=(time.time_ns()-start)/1e6, bytes=size)
