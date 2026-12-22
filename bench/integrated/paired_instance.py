"""Resident instanced path versus Cycles. Run each invocation under the GPU FIFO.

Use a fresh work directory for each input .blend. Run 'reference' and 'capture'
once, then 'pair' per seed. Only a high-sample reference and scene buffers may
be reused. Neither the timing nor an image from a previous pair is an input.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sysconfig
from pathlib import Path

import numpy as np
import cycles_policy

from equal_noise import load, passes, score
from release_policy import camera_plan, camera_parameters, layer_samples
from volume_camera import verify as verify_camera

ROOT = Path(__file__).resolve().parents[2]
HUGE = ROOT / "bench/huge"
COMPAT = ROOT / "bench/integrated/compat"
CONTROLS = (
    ("max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces"),
    ("transparent_max_bounces", "volume_bounces", "blur_glossy", "filter_width"),
    ("sample_clamp_direct", "sample_clamp_indirect", "caustics_reflective", "caustics_refractive"),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, shape, expected):
    if digest(path) != expected:
        raise ValueError(f"changed pixels: {path}")
    return load(path, shape)


def check_trace(data, controls, spp, seed):
    expected = np.array([[controls[k] for k in row] for row in CONTROLS], np.float32)
    if not (data["metal_rt"] and data["seed"] == seed and data["spp"] == spp
            and data["pixel_filter"] == controls["pixel_filter_type"]
            and [data["width"], data["height"]] == controls["res"]
            and np.array_equal(np.array(data["effective_controls"], np.float32), expected)):
        raise ValueError("instanced camera, sample budget or transport mismatch")


def check_sampling(trace, cap, controls=None):
    """Require one complete, area-weighted receipt per timed frame."""
    receipt = trace.get("adaptive") or {}
    mode = os.getenv("NB_INSTANCED_DETAIL", "0")
    if mode not in ("0", "1"):
        raise ValueError("invalid camera detail policy")
    detail = "measured_edges" if mode == "1" else "oidn"
    group = trace.get("sample_group")
    profile = dict(controls or {}, samples=cap)
    goal, _, first, _ = camera_parameters(profile, cap)
    if (group not in (1, 2, 4) or cap % group or receipt.get("tile") != 1
            or receipt.get("estimator") != "cycles_half"
            or (mode == "0" and any(trace.get(k) for k in (
                "filter_isolated", "variance_filter", "primary_match", "guide_contrast", "optical_reconstruction")))
            or receipt.get("filter") != "inverse_cdf" or trace.get("shared_filter") is not False
            or trace.get("reconstructed_guides") is not True or receipt.get("detail") != detail
            or np.float32(receipt.get("target")) != np.float32(goal)
            or receipt.get("pilot") != first
            or len(receipt.get("frames", [])) != 3):
        raise ValueError("missing uniform adaptive sampling policy")
    pixels = trace["width"] * trace["height"]
    for frame in receipt["frames"]:
        verify_camera(dict(frame, estimator=receipt["estimator"]), trace["width"], trace["height"], cap,
                      sampling=profile)
        counts = frame["histogram"]
        if (len(counts) != cap + 1 or any(type(n) is not int or n < 0 for n in counts)
                or sum(counts) != pixels):
            raise ValueError("incomplete adaptive sample map")
        used = [i for i, n in enumerate(counts) if n]
        if (min(used) < receipt["pilot"] or any(i % group for i in used)
                or min(used) != frame["min"] or max(used) != frame["max"]
                or abs(sum(i * counts[i] for i in used) / pixels - frame["mean"]) > 1e-9
                or not np.isfinite(frame["mean"])):
            raise ValueError("invalid adaptive sample distribution")


def warm(frames):
    if len(frames) != 3 or not all(np.isfinite(x) and x > 0 for x in frames):
        raise ValueError("expected one cold and two complete resident frames")
    return statistics.median(frames[1:])


def check_pair(control, post, spp, seed, denoise=False, guides=False, uniform=False):
    """Validate both sides and all layer clocks before reading a scored frame."""
    controls = control["transport"]
    cr, = control["rows"]
    if uniform:
        controls = dict(controls, samples=cr["spp"])
    if uniform and (spp, guides) != camera_plan(controls):
        raise ValueError("trace does not follow the uniform camera plan")
    if (cr["seed"], cr["spp"]) != (seed, spp if uniform else 32) or seed in (233, 9941):
        raise ValueError("wrong Cycles timing seed or sample budget")
    if any(post[k] != control[k] for k in ("configured", "project_device", "version")):
        raise ValueError("changed compositor or Blender build")
    if any(post[k] != controls[k] for k in ("camera", "frame", "view", "look", "exposure", "gamma")):
        raise ValueError("changed camera or display controls")
    overrides = {name: count for name, active, count in controls["layers"] if active}
    if controls["compositor"]:
        traces = post["layer_traces"]
        required = overrides.keys()
        if not required or any(post[key].keys() != required for key in ("layer_traces", "layer_passes", "layer_samples")):
            raise ValueError("incomplete layer coverage")
    else:
        name, = overrides
        traces = {name: post["trace"]}
    for name, trace in traces.items():
        budget = layer_samples(post.get("layer_mode", "USE"), spp, overrides[name])
        if controls["compositor"] and post["layer_samples"][name] != budget:
            raise ValueError("different sample budgets at normalization and trace")
        check_trace(trace, controls, budget, seed)
        if trace.get("denoiser") != ("metal_oidn" if denoise else None) or bool(trace.get("denoise_guides")) != guides:
            raise ValueError("different denoising policy")
        if uniform and not (denoise and guides and trace.get("noisy_guides") is False
                            and trace.get("guide_prefilter") == "accurate"
                            and trace.get("guide_normal") == "camera_forward_z"):
            raise ValueError("missing uniform camera guides")
        if uniform:
            check_sampling(trace, budget, controls)
        warm(trace["trace_ms"])
        if denoise:
            warm(trace["denoise_ms"])
    return warm([r["ms"] for r in post["rows"]]), warm(cr["ms"])


def run(args):
    blend = args.blend.resolve(strict=True)
    base = args.work.resolve()
    phase = args.action
    uniform = getattr(args, "uniform", False)
    if uniform:
        if phase != "pair" or args.spp is not None or args.metal_oidn or args.metal_guides:
            raise ValueError("--uniform is a complete pair policy and cannot be overridden")
        settings = json.loads((base / "reference/cycles.json").read_text())["transport"]
        args.spp, args.metal_guides = camera_plan(dict(settings, samples=32, use_adaptive_sampling=True,
                                                    adaptive_threshold=cycles_policy.DEFAULT_THRESHOLD))
    elif args.spp is None:
        args.spp = 12
    denoise = args.metal_oidn or args.metal_guides
    suffix = "-uniform" if uniform else "-guided" if args.metal_guides else "-oidn" if denoise else ""
    dest = base / (f"pair-{args.seed}-{args.spp}{suffix}" if phase == "pair" else phase)
    dest.mkdir(parents=True, exist_ok=False)
    source = digest(blend)
    cfg = dict(scene=blend.stem, blend=str(blend), height=1080, profile=args.profile)
    env = dict(os.environ, NB_MATERIAL_NODES="1", NB_PACK_IMAGES="1", NB_LARGE_ATLAS="1",
               NB_CLAMP_INDIRECT="1", NB_PHYSICS_REFERENCE="0", INTEGRATED_FOOTPRINT="1")

    def blender(name, script, job, hook=None):
        cmd = [args.blender, "-b", "--factory-startup", "-Y", "-t", "6", "--python-exit-code", "1"]
        if hook:
            cmd.extend(["-P", COMPAT / hook])
        cmd.extend(["-P", HUGE / script, "--", json.dumps(job)])
        path = dest / (name + ".log")
        with path.open("x") as f:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
        log = path.read_text()
        if "Metal retry" in log or "GPU Hang" in log:
            raise RuntimeError("GPU retry")
        row, = [json.loads(s[7:]) for s in log.splitlines() if s.startswith("RESULT ")]
        row["source_sha256"] = source
        (dest / (name + ".json")).write_text(json.dumps(row, indent=2))
        return row

    def cycles(sweep):
        row = blender("cycles", "project.py",
                      dict(cfg, src=str(blend), backend="cycles", rigs=False, debug=False,
                           dest=str(dest), compositor="project", sweep=sweep, cycles_control=True,
                           **(dict(cycles_protocol=cycles_policy.POLICY,reference=phase=="reference")
                              if uniform or phase=="reference" else {})))
        if not (row["persistent"] and row["transport"]["rt"] == "ON"
                and row["transport"]["backend"] == "GPU"):
            raise RuntimeError("expected resident Cycles Metal RT")
        return row

    if phase == "reference":
        return cycles("256:233:1,256:9941:1")["rows"]
    ref = base / "reference"
    refrow = json.loads((ref / "cycles.json").read_text())
    if source != refrow["source_sha256"] or [(r["spp"], r["seed"]) for r in refrow["rows"]] != [(256, 233), (256, 9941)]:
        raise ValueError("wrong reference or source project")
    controls = refrow["transport"]
    w, h = controls["res"]
    layers = [name for name, active, _ in controls["layers"] if active]
    folders = {name: str(base / "capture" / f"layer{i}") for i, name in enumerate(layers)}
    if phase == "capture":
        from packed_streams import pack
        for i, name in enumerate(layers):
            Path(folders[name]).mkdir()
            blender(f"capture{i}", "instanced.py",
                    dict(cfg, view_layer=name, out=folders[name], bulk_mesh=True, edits=None,
                         seal=False, pillow=sysconfig.get_paths()["purelib"]), "instance_entry.py")
            if args.pack_geometry:
                pack(folders[name])
        return folders
    if args.seed in (233, 9941):
        raise ValueError("test seed overlaps reference")
    for i in range(len(layers)):
        info = json.loads((base / f"capture/capture{i}.json").read_text())
        if info["source_sha256"] != source:
            raise ValueError("wrong scene export")
    a, b = [read(ref / f"{r['spp']}-{r['seed']}.rgb", (h, w, 3), r["rgb_sha256"]) for r in refrow["rows"]]
    if np.array_equal(a, b):
        raise ValueError("reference seeds produced identical frames")
    target = (a + b) * 0.5
    del a, b
    control = cycles(f"32:{args.seed}:3")
    if any(control[k] != refrow[k] for k in ("version", "configured", "project_device")):
        raise ValueError("changed Cycles controls")
    if uniform:
        cycles_policy.check_project(control["transport"],control["sampling"],False)
        cycles_policy.check_project(controls,refrow["sampling"],True)
        if cycles_policy.static_transport(control["transport"]) != cycles_policy.static_transport(controls):
            raise ValueError("changed project transport")
        controls = dict(control["transport"], samples=control["rows"][0]["spp"])
    elif {k:v for k,v in controls.items() if k != "use_sample_subset"} != control["transport"]:
        raise ValueError("changed Cycles controls")
    active = controls["compositor"]
    if not active and len(layers) != 1:
        raise ValueError("an inactive compositor needs one output layer")
    post = blender("post", "composite.py" if active else "plain_output.py",
                   dict(cfg, live=True, denoise=denoise, guides=args.metal_guides, uniform=uniform,
                        sampling_profile=controls,
                        use_denoising=controls["use_denoising"], seed=args.seed, width=w, spp=args.spp, count=3,
                        layer_sources=folders, source=folders[layers[0]], out=str(dest), compositor="project"),
                   "compositor_entry.py" if active else None)
    neo_ms, cy_ms = check_pair(control, post, args.spp, args.seed, denoise, args.metal_guides, uniform)
    cr, = control["rows"]
    neo = score(read(dest / "2.rgb", target.shape, post["rows"][-1]["sha"]), target)
    cy = score(read(dest / f"32-{args.seed}.rgb", target.shape, cr["rgb_sha256"]), target)
    wall = [r["ms"] for r in post["rows"]]
    result = dict(uniform=uniform, source_sha256=source, ref=hashlib.sha256(target).hexdigest(), seed=args.seed,
                  cap=args.spp, metal_oidn=denoise, guides=args.metal_guides, neo=neo, cycles=cy,
                  wall=wall, cy_ms=cr["ms"], neo_warm_ms=neo_ms,
                  cycles_warm_ms=cy_ms, quality=passes(neo, cy), time=neo_ms <= cy_ms,
                  passed=passes(neo, cy) and neo_ms <= cy_ms)
    if uniform:
        from detail_gate import evaluate
        result["detail"] = evaluate(args.blender, blend, ref, refrow, dest, result)
        result["passed"] = result["passed"] and result["detail"]["passed"]
    (dest / "score.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["reference", "capture", "pair"])
    p.add_argument("blend", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    p.add_argument("--profile", choices=["scene"], required=True)
    p.add_argument("--seed", type=int, default=17431)
    p.add_argument("--pack-geometry", action="store_true", help="gzip large exported streams after capture")
    p.add_argument("--metal-oidn", action="store_true", help="denoise Image inside the measured frame")
    p.add_argument("--metal-guides", action="store_true", help="use Metal OIDN with camera albedo and normals")
    p.add_argument("--spp", type=int)
    p.add_argument("--uniform", action="store_true", help="use the same live camera policy for every project")
    print(json.dumps(run(p.parse_args()), indent=2))
