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


def pin_timing_seed(scene):
    """Keep the requested comparison seed across dependency graph updates.

    Only used in a disposable Cycles benchmark process. Animation on other
    slots, camera transforms, render controls and node graphs stays active.
    """
    animation = scene.animation_data
    if not animation:
        return 0
    channels = list(animation.drivers)
    if animation.action and animation.action_slot:
        for layer in animation.action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(animation.action_slot)
                if bag:
                    channels.extend(bag.fcurves)
    count = 0
    for channel in channels:
        if channel.data_path == "cycles.seed" and not channel.mute:
            channel.mute = True
            count += 1
    return count


def compositor_active(scene):
    return bool(scene.render.use_compositing and scene.compositing_node_group is not None)


PASS_INDEX = {"Image": 0, "Emission": 1, "Ambient Occlusion": 2, "Environment": 3,
              "Mist": 4, "Depth": 5, "Noisy Image": 6, "Alpha": 7}


def verify_depth_source(passes, spec, layer):
    expected = layer.pass_alpha_threshold if PASS_INDEX["Depth"] in passes else None
    if spec.get("depth_alpha_threshold") != expected or (expected is not None and not spec.get("camera_passes")):
        raise ValueError("capture does not match the view layer depth cutoff")


def input_passes(tree):
    """Resolve the actual supported Render Layers connections, including optional passes."""
    supported = PASS_INDEX
    channels = set()
    for link in tree.links:
        if link.from_node.type != "R_LAYERS":
            continue
        name = link.from_socket.name
        if name not in supported:
            raise ValueError(f"unrepresentable render pass {name}")
        channels.add(supported[name])
    if not channels:
        raise ValueError("missing render passes")
    return channels


# Relative standard error on sqrt of scene-linear intensity, measured before filtering.
NOISE_TARGET = 0.17
CAMERA_CAP = 48
MAX_CAMERA_CAP = 144


def camera_precision(controls):
    """Convert the input camera request to a sqrt-radiance standard error.

    On a relative film, use a three-sigma linear contrast budget. For small
    errors, sqrt(L) has half the relative variation of L. Thus three standard
    errors in linear light cost six in sqrt light. Keep the same pilot on
    all films. Without a relative error request keep the fixed film plan.
    """
    active = controls.get("use_adaptive_sampling", False)
    if type(active) is not bool:
        raise ValueError("invalid adaptive sampling switch")
    if not active:
        return CAMERA_CAP, NOISE_TARGET
    threshold = controls.get("adaptive_threshold")
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("invalid relative camera error")
    return MAX_CAMERA_CAP, min(NOISE_TARGET, max(NOISE_TARGET / 6, threshold / 2))


def camera_plan(controls):
    """One camera budget and guide policy for all live instanced film inputs.

    All live camera films provide both auxiliary buffers. Layer overrides are
    applied separately by layer_samples, including project BOUNDED and IGNORE.
    No output pixels, scene names or benchmark data are inputs to the plan.
    """
    width, height = controls["res"]
    if width < 1 or height < 1 or not any(active for _, active, _ in controls["layers"]):
        raise ValueError("missing live camera input")
    cap, _ = camera_precision(controls)
    return cap, True


def layer_samples(mode, requested, override):
    """Apply the project's per-view-layer sample policy on both sides."""
    if mode not in ("USE", "IGNORE", "BOUNDED") or requested < 1 or override < 0:
        raise ValueError("invalid layer sample policy")
    if not override or mode == "IGNORE":
        return requested
    return min(requested, override) if mode == "BOUNDED" else override
