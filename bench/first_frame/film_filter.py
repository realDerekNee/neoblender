"""CPU OIDN on the instanced renderer's linear, unguided Combined pass."""
import ctypes as ct
from pathlib import Path


def denoise(rgba, blender):
    import numpy as np
    if (rgba.ndim != 3 or rgba.shape[2] != 4 or not rgba.flags.c_contiguous or not rgba.flags.writeable
            or rgba.dtype != np.float32 or not np.isfinite(rgba).all()):
        raise ValueError("expected contiguous finite RGBA32F")
    h, w, _ = rgba.shape
    library = Path(blender).resolve().parents[1] / "Resources/lib/libOpenImageDenoise.dylib"
    api = ct.CDLL(str(library))
    handle, name, integer, size = ct.c_void_p, ct.c_char_p, ct.c_int, ct.c_size_t

    def bind(symbol, result, *args):
        fn = getattr(api, "oidn" + symbol)
        fn.argtypes = args
        fn.restype = result
        return fn

    create = bind("NewDevice", handle, integer)
    configure = bind("SetDeviceInt", None, handle, name, integer)
    commit = bind("CommitDevice", None, handle)
    error = bind("GetDeviceError", integer, handle, ct.POINTER(name))
    make = bind("NewFilter", handle, handle, name)
    image = bind("SetSharedFilterImage", None, handle, name, handle, integer, size, size, size, size, size)
    hdr = bind("SetFilterBool", None, handle, name, ct.c_bool)
    ready = bind("CommitFilter", None, handle)
    execute = bind("ExecuteFilter", None, handle)
    release = bind("ReleaseFilter", None, handle)
    close = bind("ReleaseDevice", None, handle)

    def check():
        text = name()
        if error(device, ct.byref(text)):
            raise RuntimeError(text.value)

    device = create(1)  # OIDN_DEVICE_TYPE_CPU
    if not device:
        raise RuntimeError("OIDN CPU device unavailable")
    try:
        configure(device, b"numThreads", 5)
        commit(device)
        check()
        filt = make(device, b"RT")
        if not filt:
            raise RuntimeError("OIDN RT unavailable")
        try:
            rgb = np.empty((h, w, 3), np.float32)
            for channel, plane in [(b"color", rgba), (b"output", rgb)]:
                # FLOAT3 with explicit strides leaves the input alpha untouched.
                image(filt, channel, plane.ctypes.data, 3, w, h, 0, plane.strides[1], plane.strides[0])
            hdr(filt, b"hdr", True)
            ready(filt)
            check()
            execute(filt)
            check()
            if not np.isfinite(rgb).all():
                raise ValueError("invalid denoised film")
            rgba[:, :, :3] = rgb
        finally:
            release(filt)
    finally:
        close(device)
