"""Native volume stills use the release camera plan and the saved scene controls."""

import numpy as np
import release_policy
from detail_gate import sharpness
from scene_profile import flag


def request(width, height, saved, *, sampling=None):
    """Return the gpu_bench ceiling and overrides for a single native film.

    The caller supplies the seed and the input path. The native exporter has one
    active Combined film, no per-view-layer sample overrides.
    """
    profile = dict(sampling or {}, res=[width, height], layers=[["Combined", True, 0]])
    cap, guides = release_policy.camera_plan(profile)
    return cap, {
        "NB_DEVICE": "gpu",
        "NB_PHYSICS_REFERENCE": 0,
        "NB_DENOISER": "quality",
        "NB_OIDN_DEVICE": "metal",
        "NB_OIDN_PREFILTER": "accurate",
        "NB_OIDN_QUALITY": "high",
        "NB_OIDN_VERIFY_GUIDES": 1,
        "BENCH_REQUIRE_GPU": 1,
        "BENCH_DEVICE": "gpu",
        "NB_RENDER_CORE": 0,
        "NB_CORE_TRACE": 0,
        "NB_WAVEFRONT": 1,
        "NB_ADAPTIVE": 0,
        "NB_UNIFORM_CAMERA": 1,
        **release_policy.camera_env(profile, cap),
        "NB_VOLUME_PROFILE": "scene",
        "NB_SCENE_TRANSPORT": flag(saved),
        "NB_STILL_EXACT_GUIDES": 0,
        "HB_STILL_EXACT_GUIDES": 0,
        "NB_BENCH_LINEAR": 1,
        "NB_DEBUG": 1,
        "DENOISE": int(guides),
    }


def verify(receipt, width, height, cap, *, sampling=None):
    profile = sampling or {}
    ceiling, _ = release_policy.camera_precision(profile)
    goal, minimum, first, exposure = release_policy.camera_parameters(profile, cap)
    counts = receipt.get("histogram", [])
    if (
        receipt.get("estimator") != "cycles_half"
        or np.float32(receipt.get("target")) != np.float32(goal)
        or np.float32(receipt.get("exposure")) != np.float32(exposure)
        or receipt.get("cap") != cap or cap != ceiling
        or receipt.get("minimum") != minimum or receipt.get("pilot") != first or receipt.get("step") != 16
        or len(counts) != cap + 1
        or any(type(n) is not int or n < 0 for n in counts)
        or any(counts[:first]) or any(n and i % 16 not in (0, cap % 16) for i, n in enumerate(counts))
        or sum(counts) != width * height
    ):
        raise ValueError("missing or inconsistent adaptive camera receipt")
    return sum(i * n for i, n in enumerate(counts)) / (width * height)


def windows(plan, candidate, cycles, reference):
    """Exact integer gate on native RGB8 displayed with the same view."""
    shape = plan["height"], plan["width"], 3
    for frame in (candidate, cycles, reference):
        if frame.shape != shape or frame.dtype != np.uint8:
            raise ValueError("expected native RGB8 film")

    def errors(frame, box, ref):
        d = frame[box] - ref
        return int(np.abs(d).sum(dtype=np.int64)), int((d * d).sum(dtype=np.int64))

    results = []
    for label, x, y, w, h in plan["windows"]:
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > shape[1] or y + h > shape[0]:
            raise ValueError("crop outside film")
        box = np.s_[y : y + h, x : x + w]
        ref = reference[box].astype(np.int32)

        a, b = errors(candidate, box, ref), errors(cycles, box, ref)
        edges = sharpness(candidate[box], cycles[box], ref)
        flat_exact = edges["reference_dot"] == 0 and a[1] == 0
        results.append(
            {
                "window": label,
                "values": ref.size,
                **edges,
                "neo": a,
                "cycles": b,
                "flat_exact": flat_exact,
                "passed": a[0] <= b[0]
                and a[1] <= b[1]
                and (flat_exact or edges["sharpness_pass"] is True),
            }
        )
    if not results:
        raise ValueError("no registered windows")
    return results
