"""Single-ticket paired reproductions for the three PR 73 review cases."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys

import numpy as np
from PIL import Image

from compare import PACED, check, clean_env, digest, write
from projects import CheckedQueue, check_space
from verify_ci import CONTEXT, verify_device


WALL = """env("solid", color=#000000, strength=0)
wall=box(10,.1,10)|mat("matte_white")
"""
CAMERA = 'cam("hero",pos=(0,-4,0),target=(0,0,0),lens=45)\n'
LAMP = ('lamp=box(1,.02,1)|move(0,-1,0)|mat("emissive_cyan",emission_strength=12,'
        'alpha_map="black.png",alpha_mode="mask")\n')
COVER = """cover=box(10,.1,10)|move(0,-2,0)|mat("mirror",roughness=.01)
ray_visibility("cover",camera=false)
"""
SPECS = {"mask": ("black.nb", "black.png.out.png", 96, 64, 16),
         "hidden": ("hidden.nb", "hidden.exr", 33, 25, 4),
         "hdr": ("hdr.nb", "hdr.png", 320, 200, 16)}
PASSES = ("Depth.Z", "Albedo.R", "Normal.Y")
HDR_PREFIX = "linear"
HDR_FLAGS = {"NB_AGX_ANALYTIC": "1", "NB_ADAPTIVE": "off"}
# Lease workers start at the repository root. Change directory before exec
# so both the DSL loader and renderer resolve each relative input locally.
EXEC = "import os,sys; os.chdir(sys.argv[1]); os.execv(sys.argv[2],sys.argv[2:])"


def center_passes(raw):
    """Read only the uncompressed single-part FLOAT layout from hdr_exr.rs."""
    stream = io.BytesIO(raw)

    def name(f):
        text = bytearray()
        while (b := f.read(1)) != b"\0":
            check(b and len(text) < 255, "invalid EXR string")
            text.extend(b)
        return text.decode("ascii")

    check(struct.unpack("<II", stream.read(8)) == (20000630, 2), "wrong EXR format")
    attrs = {}
    while key := name(stream):
        kind = name(stream)
        size, = struct.unpack("<I", stream.read(4))
        value = stream.read(size)
        check(key not in attrs and len(value) == size, "bad EXR attribute")
        attrs[key] = (kind, value)
    check(attrs["compression"] == ("compression", b"\0") and attrs["channels"][0] == "chlist"
          and attrs["dataWindow"] == ("box2i", struct.pack("<4i", 0, 0, 32, 24)),
          "expected uncompressed 33x25 LightMix")
    names = []
    channels = io.BytesIO(attrs["channels"][1])
    while key := name(channels):
        check(key not in names and struct.unpack("<4i", channels.read(16)) == (2, 0, 1, 1),
              "expected full-resolution FLOAT channels")
        names.append(key)
    check(set(PASSES) <= set(names), "missing guide channels")
    offsets = struct.unpack("<25Q", stream.read(25*8))
    stream.seek(offsets[12])
    check(struct.unpack("<ii", stream.read(8)) == (12, 33*4*len(names)), "bad center scanline")
    planes = np.frombuffer(stream.read(33*4*len(names)), "<f4").reshape(len(names), 33)
    values = {key: float(planes[names.index(key), 16]) for key in PASSES}
    check(all(map(math.isfinite, values.values())), "nonfinite center sample")
    return values


def prepare(scene, root, directory, control):
    directory.mkdir()
    script, filename, w, h, spp = SPECS[scene]
    names = [script]
    extra = []
    if scene == "hdr":
        names.append("synthetic.hdr")
        for name in names:
            shutil.copyfile(root / name, directory / name)
            check(digest(directory / name) == digest(root / name), "HDR input changed")
        check('hdri="synthetic.hdr"' in (directory / script).read_text(), "unexpected HDR path")
        extra = ["--seed", "1"]
    else:
        if scene == "mask":
            names.append("black.png")
            shutil.copyfile(root / "black.png", directory / "black.png")
            check(digest(directory / "black.png") == digest(root / "black.png"), "mask input changed")
            with Image.open(directory / "black.png") as image:
                check(not np.asarray(image.convert("RGB")).any(), "mask is not black")
        else:
            extra = ["--exr-compression", "none"]
        variant = "" if control else (LAMP if scene == "mask" else COVER)
        (directory / script).write_text(WALL + variant + CAMERA)
    mode = "lightmix" if scene == "hidden" else "pathtrace"
    argv = ["eval", script, "--" + mode, filename, "--device", "gpu", "-W", str(w), "-H", str(h),
            "-s", str(spp), *extra, "--no-denoise", "--json"]
    return dict(argv=argv, inputs={n: digest(directory / n) for n in names}, output=filename)


def shader_route(log, directory, artifacts):
    # A 'source still base cause=settings' message only rules out the
    # specialized library. The generic cache is tried before compilation.
    files = list((directory / ".cache/neoblender").glob("metal_pt_*.metallib"))
    generic = artifacts / "candidate/shaders/metal_pt.metallib"
    cached = {p.name: digest(p) for p in files}
    matched = bool(cached) and generic.is_file() and set(cached.values()) == {digest(generic)}
    lines = [s for s in log.splitlines() if s.startswith(("nb: embedded still ", "nb: source still ",
                                                          "hb: metal library "))]
    runtime = any(s.startswith("hb: metal library ") for s in lines)
    if re.search(r"^nb: embedded still base bytes=\d+ ok=true", log, re.M):
        route = "embedded_base"
    elif matched and not runtime:
        route = "generic_precompiled"
    elif runtime and not cached:
        route = "runtime_source"
    else:
        # Extra shader variants can compile even if the base was loaded.
        route = "unresolved"
    return dict(base=route, diagnostics=lines, cache_sha256=cached, generic_matches_ci=matched)


def cli_report(log):
    rows = [json.loads(s) for s in log.splitlines() if s.startswith("{") and '"neoblender-cli-v1"' in s]
    check(len(rows) == 1, "expected one CLI JSON report")
    return rows[0]


def hdr_aov(path):
    """Read finish_hdr's little-endian color, albedo and normal FLOAT RGB planes."""
    w, h = SPECS["hdr"][2:4]
    expected = 8 + w*h*3*3*4
    check(path.is_file() and not path.is_symlink(), "missing or invalid HDR AOV")
    check(path.stat().st_size == expected, "incomplete or oversized HDR AOV")
    raw = path.read_bytes()
    check(len(raw) == expected and struct.unpack_from("<II", raw) == (w, h), "wrong HDR AOV dimensions")
    planes = np.frombuffer(raw, dtype="<f4", offset=8).reshape(3, h, w, 3)
    check(np.isfinite(planes).all(), "nonfinite HDR AOV")
    rgb = planes[0].mean(axis=(0, 1), dtype=np.float64)
    return dict(file=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                width=w, height=h, mean_rgb=rgb.tolist(),
                mean_y=float(rgb @ [.2126, .7152, .0722]))


def evidence(scene, log, row, folder, artifacts):
    row["guard"] = verify_device(log)
    row["shader"] = shader_route(log, folder, artifacts)
    cli = cli_report(log)
    check(cli["ok"], "CLI reported failure")
    kind = "lightmix" if scene == "hidden" else "pathtrace"
    asset, = [a for a in cli["artifacts"] if a["kind"] == kind]
    d = row["details"] = asset["details"]
    path = folder / row["output"]
    check(Path(asset["path"]).resolve() == path and path.is_file(), "wrong output path")
    check(d["device"] == "metal" and d["denoiser"] == "none" and
          (d["width"], d["height"], d["requested_spp"]) == SPECS[scene][2:], "wrong render settings")
    check(all(digest(folder / name) == sha for name, sha in row["inputs"].items()), "input changed")
    row["sha256"] = digest(path)
    if scene == "hidden":
        check(d["compression"] == "none", "expected raw LightMix")
        row["center"] = center_passes(path.read_bytes())
        return
    if scene == "hdr":
        check(d["seed"] == 1, "wrong HDR seed")
        check(d.get("agx_profile") == "analytic", "expected analytic AgX")
        check("HB_DUMP_AOV:" not in log, "HDR AOV write failed")
        row["aov"] = hdr_aov(folder / (HDR_PREFIX + ".aov"))
    with Image.open(path) as img:
        check(img.format == "PNG" and img.size == SPECS[scene][2:4], "wrong PNG")
        rgb = np.asarray(img.convert("RGB"))
    row.update(mean_rgb8=rgb.mean(axis=(0, 1)).tolist(), mean=float(rgb.mean()), max_rgb8=int(rgb.max()),
               nonblack_pixels=int(np.any(rgb != 0, axis=2).sum()))
    return rgb


def compare_pair(scene, rows, frames):
    check(len({r["guard"]["registry"] for r in rows.values()}) == 1, "GPU changed")
    if scene == "hidden":
        def wall(v):
            return abs(v["Depth.Z"] - 3.95) < .01 and v["Albedo.R"] > .5 and abs(v["Normal.Y"] + 1) < .01

        test, control = (rows[k]["center"] for k in ("test", "control"))
        return dict(test_wall=wall(test), control_wall=wall(control),
                    delta={k: test[k] - control[k] for k in PASSES})
    delta = np.abs(frames["test"].astype(np.int16) - frames["control"].astype(np.int16))
    result = dict(changed_pixels=int(np.any(delta != 0, axis=2).sum()), max_abs_rgb8=int(delta.max()),
                  mean_abs_rgb8=float(delta.mean()))
    if scene == "mask":
        result.update(test_black=rows["test"]["max_rgb8"] == 0, control_black=rows["control"]["max_rgb8"] == 0)
    else:
        check(rows["test"]["inputs"] == rows["control"]["inputs"], "different HDR inputs")
        result["delta_mean_y"] = rows["test"]["aov"]["mean_y"] - rows["control"]["aov"]["mean_y"]
        result["precompiled_vs_runtime"] = (
            rows["test"]["shader"]["base"] in ("embedded_base", "generic_precompiled")
            and rows["control"]["shader"]["base"] == "runtime_source")
    return result


def run(args, report):
    worker = args.artifacts / "candidate/neoblender"
    raw = worker.read_bytes()
    markers = (b"NB_REVIEW_GUARD_MS", b"NB_REVIEW_COMMANDS", b"NB_REVIEW_DEVICE", b"NB_REVIEW_LIMIT")
    check(os.access(worker, os.X_OK) and all(s in raw for s in markers), "missing guarded candidate worker")
    del raw
    report["worker_sha256"] = digest(worker)
    queue = CheckedQueue(CONTEXT, args.out)
    frames = {}
    for role in ("test", "control"):
        folder = args.out / role
        row = report["rows"][role] = prepare(args.scene, args.inputs, folder, role == "control")
        row["metallib"] = "0" if args.scene == "hdr" and role == "control" else "1"
    write(args.out / "result.json", report)
    with queue.take("audit73-" + args.scene) as ticket:
        for role, row in report["rows"].items():
            check_space(args.out)
            folder = args.out / role
            env = dict(clean_env(), **PACED, NB_DEBUG="1", NB_REVIEW_GUARD_MS="100",
                       NB_STILL_METALLIB=row["metallib"], NB_CACHE_DIR=str(folder / "cache"),
                       HOME=str(folder), TMPDIR=str(folder))
            if args.scene == "hdr":
                row["hdr_flags"] = dict(HDR_FLAGS, NB_DUMP_AOV=HDR_PREFIX)
                env.update(HDR_FLAGS, NB_DUMP_AOV=str(folder / HDR_PREFIX))
            cmd = [sys.executable, "-B", "-c", EXEC, folder, worker, *row["argv"]]
            row["log"] = str((ticket.path / (role + ".log")).relative_to(args.out))
            try:
                log = ticket.call(role, cmd, env)
                frames[role] = evidence(args.scene, log, row, folder, args.artifacts)
            except Exception:
                log_path = args.out / row["log"]
                if log_path.is_file():
                    text = log_path.read_text(errors="replace")
                    row["log_tail"] = text[-1800:]
                    try:
                        row["cli_error"] = cli_report(text).get("error")
                    except ValueError:
                        pass
                raise
            write(args.out / "result.json", report)
    if args.scene == "hdr":
        for role, row in report["rows"].items():
            path = args.out / role / row["aov"]["file"]
            check(not path.is_symlink() and digest(path) == row["aov"]["sha256"], "HDR AOV changed")
    report.update(status="measured", comparison=compare_pair(args.scene, report["rows"], frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("artifacts", "inputs", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--scene", choices=SPECS, required=True)
    args = parser.parse_args()
    check(all(p.is_absolute() for p in (args.artifacts, args.inputs, args.out)), "use absolute paths")
    check_space(args.out.parent)
    args.out.mkdir()
    args.out = args.out.resolve()
    report = dict(scene=args.scene, status="pending", rows={})
    try:
        run(args, report)
    except BaseException as e:
        report.update(status="stopped", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        write(args.out / "result.json", report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
