"""R26 paired Cycles contract. Pure Python so Blender and the offline verifier use the same checks."""
from math import isclose, isfinite

POLICY = "r26-cycles-half-oidn-accurate-progressive-v2"
# Bump only for raw-film semantics. The Neo release tag and timed
# comparison protocol must not expire otherwise identical references.
RAW_POLICY = "cycles-raw-f32-full-film-noisy-image-v2"
DEFAULT_THRESHOLD = 0.01  # 5.3.0 02f0899d78e3. Also checked against RNA at run time.
DENOISING = dict(denoiser="OPENIMAGEDENOISE", denoising_quality="HIGH",
                 denoising_input_passes="RGB_ALBEDO_NORMAL",
                 denoising_prefilter="ACCURATE", denoising_use_gpu=True)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


# The low substream IDs include the two independent R24 roots. A distinct
# deterministic seed per extra block also advances layers with sample overrides.
STRIDE = 104729


def ref_seed(root, round_index):
    value = root + round_index * STRIDE
    check(0 <= round_index and 0 < root < STRIDE and value < 2**31, "reference seed exhausted")
    return value


def full_region(r):
    return not r.use_border or (
        r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y
    ) == (0.0, 0.0, 1.0, 1.0)


def assert_threshold(value):
    check(type(value) in (float, int) and isclose(value, DEFAULT_THRESHOLD, abs_tol=1e-8),
          "expected Blender 5.3 adaptive threshold")


def validate(doc, reference):
    check(type(reference) is bool and doc.get("protocol") == (RAW_POLICY if reference else POLICY), "missing R26 Cycles receipt")
    check(doc.get("reference") is reference and doc.get("use_denoising") is (not reference)
          and doc.get("use_adaptive_sampling") is (not reference) and type(doc.get("use_sample_subset")) is bool
          and (reference or not doc["use_sample_subset"]),
          "R26 requires raw references and adaptive denoised timings")
    if reference:
        check(doc.get("layers") == [] and doc.get("adaptive_threshold") is None,
              "unexpected reference processing")
    else:
        assert_threshold(doc.get("adaptive_threshold"))
        exposure = doc.get("film_exposure")
        check(type(exposure) in (float, int) and isfinite(exposure) and exposure >= 0,
              "missing or invalid film exposure")
        check(doc.get("adaptive_min_samples") == 0 and all(doc.get(k) == v for k,v in DENOISING.items())
              and doc.get("layers") and all(enabled is True for _,enabled in doc["layers"]),
              "missing per-layer Accurate OIDN or default adaptive minimum")
    return doc


def configure(sc, reference, subset=None):
    """Called before the clock. Assert RNA defaults, then read settings back after every render."""
    c = sc.cycles
    c.use_sample_subset = subset is not None
    if subset is not None:
        offset, count = subset
        check(reference and 0 <= offset and 0 < count < c.samples and offset+count <= c.samples,
              "only disjoint raw reference intervals may be split")
        c.sample_offset, c.sample_subset_length = offset, count
    c.use_adaptive_sampling = not reference
    c.use_denoising = not reference
    if not reference:
        props = c.bl_rna.properties
        threshold = props["adaptive_threshold"].default
        minimum = props["adaptive_min_samples"].default
        assert_threshold(threshold)
        check(minimum == 0, "unexpected Blender adaptive minimum")
        c.adaptive_threshold = threshold
        c.adaptive_min_samples = minimum
        for key, value in DENOISING.items():
            setattr(c, key, value)
        for layer in sc.view_layers:
            if layer.use:
                layer.cycles.use_denoising = True
                layer.update_render_passes()
    return receipt(sc, reference)


def receipt(sc, reference):
    c = sc.cycles
    doc = dict(protocol=RAW_POLICY if reference else POLICY,reference=reference,use_denoising=c.use_denoising,
               use_adaptive_sampling=c.use_adaptive_sampling,use_sample_subset=c.use_sample_subset,
               adaptive_threshold=None,layers=[])
    if not reference:
        doc.update({key:getattr(c,key) for key in DENOISING})
        doc.update(adaptive_threshold=c.adaptive_threshold,adaptive_min_samples=c.adaptive_min_samples,
                   film_exposure=c.film_exposure,
                   layers=[[layer.name,layer.cycles.use_denoising] for layer in sc.view_layers if layer.use])
    return validate(doc,reference)


def static_transport(info):
    """Only these camera settings differ between raw and timed instanced renders."""
    return {k:v for k,v in info.items() if k not in ("use_adaptive_sampling","use_denoising","adaptive_threshold","adaptive_min_samples","film_exposure")}


def check_project(t, doc, reference):
    validate(doc,reference)
    check(t["use_adaptive_sampling"] is (not reference) and t["use_denoising"] is (not reference) and
          t["use_sample_subset"] is False, "project sampling receipt disagrees with transport")
    if not reference:
        check(all(t.get(k) == doc[k] for k in ("adaptive_threshold", "adaptive_min_samples", "film_exposure"))
              and [name for name,active,_ in t["layers"] if active]==[name for name,_ in doc["layers"]],
              "adaptive settings, film exposure or enabled layer mismatch")
