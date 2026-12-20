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


def phase_order(n):
    """Keep neighbouring reconstruction footprints apart, mirror at the join."""
    import numpy as np
    return np.concatenate((np.arange(0, n, 2), np.arange(1, n, 2)[::-1]))


def _tent(a):
    import numpy as np
    b = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    b = .5 * b[1:-1] + .25 * (b[:-2] + b[2:])
    return .5 * b[:, 1:-1] + .25 * (b[:, :-2] + b[:, 2:])


def develop(pixels, blender, shared):
    """Denoise one Combined plane. The renderer can splat a ray into 3x3 pixels.

    A shared sample leaves correlated texture that a single RT pass may keep.
    Detect a high contrast floor across the frame, using a sparse set of
    adjacent pairs. Smooth films retain the original single pass. Neither
    the gate nor a reference image participates in this decision.
    """
    import numpy as np
    h, w, _ = pixels.shape
    contrast = 0.
    if shared and min(h, w) >= 32:
        luma = pixels[::4, :, :3] @ np.array([.2126, .7152, .0722], np.float32)
        left, right = luma[:, :-1], luma[:, 1:]
        floor = .1 * float(np.abs(luma).mean()) + 1e-6
        contrast = float(np.median(np.abs(left - right) / (np.abs(left) + np.abs(right) + floor)))
    split = contrast > .05
    if split:
        original = pixels[:, :, :3].copy()
        # Pack four interleaved subimages in one full-size OIDN invocation.
        # Only the scatter is in-place. All phase pixels have a unique owner.
        order = np.ix_(phase_order(h), phase_order(w))
        packed = np.ascontiguousarray(pixels[order])
        denoise(packed, blender)
        pixels[order] = packed
    denoise(pixels, blender)
    if split:
        # Preserve the original radiance on high-contrast boundaries selected
        # from the *cleaned* image. A lone noisy sample cannot open its own edge.
        rgb = pixels[:, :, :3]
        base = _tent(rgb)
        floor = .5 * float(np.abs(original).mean()) + 1e-6
        local = np.max(np.abs(rgb - base) / (np.abs(base) + floor), axis=2, keepdims=True)
        retain = np.minimum(1., 3. * _tent(local))
        rgb += (original - rgb) * retain
        if not np.isfinite(rgb).all():
            raise ValueError("invalid detail reconstruction")
    return dict(shared_filter=shared, median_contrast=contrast, phases=4 if split else 1)
