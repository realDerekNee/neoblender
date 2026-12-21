"""One feature set, renderer path and safety policy across all release measurements."""
from pathlib import Path

REQUIRED = {"bench-linear", "huge-scenes"}
ARTIFACTS = {"neoblender_render", "gpu_bench", "production", "instanced", "volume_frames", "volume_ir"}


def require_build(features):
    # Cargo unifies the CLI's neoblender_render dependency with the other targets.
    if "neoblender" not in features or not ARTIFACTS.issubset(features):
        raise ValueError("incomplete set of renderer artifacts")
    if any(not REQUIRED.issubset(features[name]) for name in ARTIFACTS):
        raise ValueError("mixed feature sets")


def select_backend(path, *, sequence=False):
    """No scene ID, timing, geometry threshold, device, or performance lookup."""
    extension = Path(path).suffix.lower()
    if extension == ".blend" and not sequence:
        return "instanced"
    if extension == ".nb":
        return "neoblender" if sequence else "gpu_bench"
    raise ValueError("unsupported release input")


def require_fresh_guides(flags):
    """Cross-renderer timings always include the current frame's prefilters."""
    if not isinstance(flags, dict):
        raise ValueError("invalid prefilter flags")
    # Historical trials scrub both prefixes before applying flags. The default
    # is off. Match the renderer's NB_ precedence over the legacy HB_ spelling.
    value = flags.get("NB_STILL_EXACT_GUIDES", flags.get("HB_STILL_EXACT_GUIDES", 0))
    if str(value) != "0":
        raise ValueError("guide reuse belongs in a separate editing trial")


def validate_product(flags, width, height, cap, seed):
    require_fresh_guides(flags)
    # The R8 explicit-core 1080p control crashed before completing its sample batch.
    # Keep product stills on the non-explicit route, not just a different seed.
    if str(flags.get("NB_RENDER_CORE")) != "0" or str(flags.get("NB_CORE_TRACE", 0)) != "0":
        raise ValueError("explicit product core retired for this release")
    if str(flags.get("NB_WAVEFRONT")) != "1":
        raise ValueError("a wavefront request is mandatory for product stills")
    if (int(width), int(height)) != (1280, 720) or int(cap) <= 0 or int(seed) < 0:
        raise ValueError("unregistered product render")
    if str(flags.get("NB_CORE_NET", "")) == "joint":
        raise ValueError("unvalidated joint prefilter")


def compositor_active(scene):
    return bool(scene.render.use_compositing and scene.compositing_node_group is not None)


def input_passes(tree):
    """Resolve the actual supported Render Layers connections, including optional passes."""
    supported = {"Image": 0, "Emission": 1, "Ambient Occlusion": 2}
    channels = set()
    for link in tree.links:
        if link.from_node.type != "R_LAYERS":
            continue
        name = link.from_socket.name
        if name not in supported:
            raise ValueError(f"unrepresentable render pass {name}")
        channels.add(supported[name])
    if 0 not in channels:
        raise ValueError("missing Combined")
    return channels
