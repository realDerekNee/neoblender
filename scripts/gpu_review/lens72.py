"""One guarded Studio ticket for a PR 72 fixture. No automatic retries."""
import argparse
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import sys

import numpy as np
from PIL import Image

from audit73 import cli_report
from compare import PACED, check, clean_env, data, digest, jsonlines, write
from motion import FAILED
from projects import CheckedQueue, DiskGuard, check_space
from verify_ci import CONTEXT, receipt_text, verify_device


# The only executable fixture is the reviewed mirror generator. Pin its bytes.
MIRROR = "0d977f4c2a706d6bf73fb5e7484a5ff54f54b6cc2b2a4955cddfcf105fca92f7"
LENSES = ("hold", "step", "zoom")
LOCAL_IO = re.compile(r"^nb: Metal animation trace failed \(No such file or directory \(os error 2\)\)$", re.M)


def difference(a, b):
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return dict(changed_pixels=int(np.any(delta != 0, axis=-1).sum()),
                mean_abs_rgb=delta.mean(axis=(0, 1)).tolist(), max_abs=float(delta.max()))


def movie_args(name, frames, steps, spp, size):
    flags = [] if name == "weight" else ["--seed", "3"]
    if steps:
        flags.extend(["--shutter", "0.5" if name == "visibility" else "1", "--motion-steps", str(steps)])
    return ["eval", name + ".nb", "--device", "gpu", "--mp4-pathtrace", "--mp4-range", frames,
            "--mp4", name + ".mp4", *flags, "-W", str(size[0]), "-H", str(size[1]), "-s", str(spp),
            "--no-denoise", "--json"]


def video_proof(log, name, interval, spp, size, dump=False):
    cli = cli_report(log)
    check(cli["ok"], "CLI failed")
    d, = [a["details"] for a in cli["artifacts"] if a["kind"] == "mp4"]
    first, last = map(int, interval.split(":"))
    check((d["width"], d["height"]) == size and d["frames"] == last-first+1
          and d["frame_range"] == [first, last] and d["requested_spp"] == spp
          and d.get("seed") == (None if name == "weight" else 3)
          and d["denoiser"] == "none", "wrong movie settings")
    check(d["gpu"] and d["cpu_frames"] == 0 and d["gpu_pipeline_slots"] > 0
          and d["sample_reuse_frames"] == d["static_reuse_frames"] == 0, "not a fresh Metal movie")
    if not dump:
        check(not d["single_frame_gpu_frames"] and d["timing"]["trace_gpu_ms"] > 0,
              "lost incremental GPU tracing")
    return d


def check_log(log, dump):
    # The one induced ENOENT is the subject of the dump case. Never mask
    # incomplete Metal commands, retries or unrelated failures.
    text = LOCAL_IO.sub("", log) if dump else log
    check(not FAILED.search(receipt_text(text)), "worker or GPU error, stop this case")


class Watch(DiskGuard):
    def __init__(self, out, ticket, dump):
        super().__init__(out)
        self.ticket, self.dump = ticket, dump

    def attach(self, tag, pid):
        super().attach(tag, pid)
        self.log = self.ticket.path / (tag + ".log") if not tag.startswith("decode-") else None

    def wait(self, proc, timeout):
        if self.log:
            check_log(self.log.read_text(errors="replace"), self.dump)
        super().wait(proc, min(timeout, .025))


def green(path, spp):
    raw = np.fromfile(path / "c.f32", dtype="<f4").reshape(60, 100, 4)
    count = np.fromfile(path / "a.f32", dtype="<f4").reshape(60, 100, 4)[:, :, 3]
    check(np.all(count == spp) and np.isfinite(raw[:, :, :3]).all(), "invalid shutter accumulators")
    # The former y=30 lies on the silhouette. Compare a 7x7 interior on each side.
    tiles = np.stack([raw[21:28, x-3:x+4, 1] for x in (30, 70)]).astype(float)
    samples = tiles.mean(axis=(1, 2))
    return dict(centers=[[30, 24], [70, 24]], side=7,
                range_green=[[float(t.min()), float(t.max())] for t in tiles],
                raw_green=samples.tolist(), linear_green=(samples/spp).tolist(),
                absolute_gap=float(abs(samples[0]-samples[1])/spp),
                sha256={s: digest(path / s) for s in ("a.f32", "c.f32", "n.f32")})


def controls(args, report):
    """Require the same one-step zoom control and device before the optional fault case."""
    root = Path(os.environ.get("LENS72_CONTROL", args.out.parent / "lens")).resolve()
    previous = data(root / "result.json")
    ticket = root / "tickets/lens72-lens"
    lease = data(ticket / "lease.json")
    check(previous["scene"] == "lens" and previous["status"] == "measured"
          and previous["worker_sha256"] == report["worker_sha256"] and lease["valid"] and not lease["device"],
          "run a valid matching lens control first")
    images = {}
    for name in ("hold", "zoom"):
        tag = f"1-{name}"
        row = previous["rows"][tag]
        log_path = ticket / (tag + ".log")
        check(digest(log_path) == lease["files"][log_path.name], "control log changed")
        log = log_path.read_text(errors="replace")
        check_log(log, False)
        device = verify_device(log)
        check(device == row["guard"] and device["registry"] == previous["registry"], "different control device")
        video_proof(log, name, "0:0", 16, (96, 64))
        check(row["argv"] == movie_args(name, "0:0", 1, 16, (96, 64)) and
              row["input_sha256"] == digest(args.inputs / (name + ".nb")), "lens inputs or flags changed")
        rgb = root / tag / (name + ".rgb")
        check(digest(rgb) == row["rgb_sha256"], "control RGB changed")
        images[name] = np.fromfile(rgb, np.uint8).reshape(64, 96, 3)
    check(np.any(images["zoom"] != images["hold"]), "one-step zoom was not a positive control")
    report.update(control=str(root), registry=previous["registry"])
    return images


def invoke(args, report, ticket, tag, argv, folder, extra):
    check_space(args.out)
    env = dict(clean_env(), **PACED, NB_REVIEW_GUARD_MS="100", HOME=str(folder), TMPDIR=str(folder),
               NB_CACHE_DIR=str(folder / "cache"), **extra)
    row = report["rows"][tag]
    path = ticket.path / (tag + ".log")
    row["log"] = str(path.relative_to(args.out))
    try:
        log = ticket.call(tag, argv, env)
        check_log(log, args.scene == "dump")
        row["guard"] = verify_device(log)
        registry = row["guard"]["registry"]
        check(report.setdefault("registry", registry) == registry, "changed GPU registry")
        return log, env
    finally:
        if path.is_file():
            text = path.read_text(errors="replace")
            row["diagnostics"] = [s for s in text.splitlines() if s.startswith(("nb:", "NB_REVIEW_", "verified_"))]
            if sys.exc_info()[0] is not None:
                row["log_tail"] = text[-2000:]
                try:
                    row["cli_report"] = cli_report(text)
                except ValueError:
                    pass


def movie(args, report, ticket, tag, name, steps, spp, size=(96, 64), interval="0:0"):
    folder = args.out / tag
    folder.mkdir()
    src = folder / (name + ".nb")
    if name == "visibility":
        text = (args.inputs / "shutter-hidden.nb").read_text()
        check(text.count('mat("matte_white")') == 1 and text.count("emissive_cyan") == 1
              and text.count('ray_visibility("cover",camera=false)') == 1, "wrong animation input")
        lines = [line for line in text.splitlines()
                 if not (tag != "hidden" and line.startswith("ray_visibility("))
                 and not (tag == "wall" and line.startswith("cover="))]
        src.write_text("\n".join(lines) + "\n")
    elif name == "midcut":
        step = (args.inputs / "step.nb").read_text()
        check(step.count("0..1") == 1, "unexpected step interval")
        src.write_text(step.replace("0..1", "0..0.5"))
    else:
        shutil.copyfile(args.inputs / src.name, src)
    flags = movie_args(name, interval, steps, spp, size)
    row = report["rows"][tag] = dict(argv=flags, input_sha256=digest(src))
    extra = dict(NB_VIDEO_RGB="1", NB_ANIM_LOG_COUNTS="1", NB_ANIM_TEMPORAL_REUSE="0")
    dump = args.scene == "dump"
    if dump:
        path = args.out / "nonexistent/subdir"
        check(not path.parent.exists() and not path.parent.is_symlink(), "dump parent must be absent")
        extra["NB_ANIM_SHUTTER_DUMP"] = str(path)
    if name == "weight":
        (folder / "linear").mkdir()
        extra["NB_ANIM_SHUTTER_DUMP"] = str(folder / "linear")
    if name == "area":
        extra.update(NB_ANIM_STAGE_DIR=str(folder / "stages"), NB_ANIM_STAGE_FRAMES="0,1")
    # The fixtures have no relative assets. Give the worker absolute paths.
    argv = [args.worker, *(folder / s if s.endswith((".nb", ".mp4")) else s for s in flags)]
    log, env = invoke(args, report, ticket, tag, argv, folder, extra)
    row["details"] = video_proof(log, name, interval, spp, size, dump)
    if name == "weight":
        row["linear"] = green(folder / "linear", spp)
    if dump:
        row["local_io_error"] = bool(LOCAL_IO.search(log))
        check(not path.parent.exists(), "unexpected dump directory creation")
    rgb = src.with_suffix(".rgb")
    video = src.with_suffix(".mp4")
    decode = ticket.call("decode-" + tag, [args.ffmpeg, "-nostdin", "-hide_banner", "-hwaccel", "none",
                         "-i", video, "-map", "0:v:0", "-fps_mode", "passthrough",
                         "-f", "rawvideo", "-pix_fmt", "rgb24", rgb], env)
    check(re.search(r"Video: h264[^\n]*\bgbrp\b", decode), "expected RGB H.264")
    frames = np.fromfile(rgb, np.uint8).reshape(row["details"]["frames"], size[1], size[0], 3)
    row.update(rgb_sha256=digest(rgb), movie_sha256=digest(video), mean_rgb8=frames.mean(axis=(1, 2)).tolist())
    write(args.out / "result.json", report)
    return frames[-1]


def stage_patch(root):
    """Compare the last raw trace display plane in each clip, before TAA."""
    shots = {}
    for tag, expected in (("pair", 2), ("single", 1)):
        planes = sorted((root / tag / "stages").glob("*-trace.png"))
        if len(planes) != expected:
            return {"status": "unavailable", "tag": tag, "recorded": len(planes)}
        with Image.open(planes[-1]) as im:
            check(im.size == (80, 48), "wrong emitter stage dimensions")
            shots[tag] = np.array(im.convert("RGB"))[20:28, 36:44]
    return dict(status="trace_before_temporal", xywh=[36, 20, 8, 8],
                difference=difference(shots["pair"], shots["single"]),
                mean_rgb8={k: v.mean(axis=(0, 1)).tolist() for k, v in shots.items()})


def mirror(args, report, ticket):
    script = args.out / "instanced72.py"
    shutil.copyfile(args.inputs / script.name, script)
    check(digest(script) == MIRROR, "unexpected mirror fixture")
    report["generator_sha256"] = MIRROR
    module = runpy.run_path(str(script))
    films = {}
    for name, reflections, limit in module["CASES"]:
        if name == "one" and args.scene == "instanced-rest":
            # A JSON success field triggered the old log parser. Only accept the
            # exact completed control, never replay a command or recover a fault.
            root = args.out.parent / "instanced"
            old = data(root / "result.json")
            prior = root / "tickets/lens72-instanced"
            lease = data(prior / "lease.json")
            cmd, = lease["commands"]
            check(lease["error"] == "worker or GPU error, stop this case" and not lease["valid"]
                  and not lease["device"] and not lease["events"] and not lease["competitors"]
                  and cmd["rc"] == 0 and cmd["log"] == "one.log" and not lease.get("watchdog")
                  and old["worker_sha256"] == report["worker_sha256"] and old["generator_sha256"] == MIRROR
                  and digest(prior / "one.log") == lease["files"]["one.log"], "invalid mirror control")
            log = (prior / "one.log").read_text()
            check_log(log, False)
            result, = jsonlines(log, "RESULT ")
            device = verify_device(log)
            check(result["archive"]["fallback"] is False and not result["archive"]["errors"]
                  and result["metal_rt"] and result["device"] == device["name"]
                  and (result["width"], result["height"], result["spp"], result["seed"]) == (8, 8, 1, 73)
                  and all(digest(root / name / k) == v for k,v in old["rows"][name]["inputs"].items()),
                  "mirror control changed")
            report["registry"] = device["registry"]
            frame = films[name] = np.array(module["check"](root / name)).reshape(8, 8, 3)
            report["rows"][name] = dict(prior=str(root), guard=device, timing_excluded=True,
                                         film_sha256=digest(root / name / "shot-0.film"),
                                         mean_rgb=frame.mean(axis=(0, 1)).tolist())
            continue
        path = args.out / name
        module["build"](path, reflections, limit)
        row = report["rows"][name] = dict(reflections=reflections, max_bounces=limit,
                                         inputs={p.name: digest(p) for p in path.iterdir()})
        log, _ = invoke(args, report, ticket, name, [args.worker, path, 1, 73, 1, "shot"], path,
                        dict(NB_INSTANCED_ARCHIVES=str(path / "archives")))
        result, = jsonlines(log, "RESULT ")
        check(result["metal_rt"] and result["device"] == row["guard"]["name"] and
              (result["width"], result["height"], result["spp"], result["seed"]) == (8, 8, 1, 73),
              "wrong instanced device or shot")
        frame = films[name] = np.array(module["check"](path)).reshape(8, 8, 3)
        row.update(mean_rgb=frame.mean(axis=(0, 1)).tolist(), minimum=float(frame.min()),
                   maximum=float(frame.max()), film_sha256=digest(path / "shot-0.film"))
        write(args.out / "result.json", report)
    return dict(white_controls=all(np.max(np.abs(films[key]-1)) <= .01 for key in ("one", "allowed")),
                limited_black=bool(np.max(np.abs(films["limited"])) <= 1e-5),
                limited_vs_allowed=difference(films["limited"], films["allowed"]))


def run(args, report):
    check_space(args.out)
    worker = "instanced" if args.scene.startswith("instanced") else "neoblender"
    args.worker = args.artifacts / "candidate" / worker
    binary = args.worker.read_bytes()
    markers = (b"NB_REVIEW_GUARD_MS", b"NB_REVIEW_DEVICE", b"NB_REVIEW_COMMANDS", b"NB_REVIEW_LIMIT")
    check(os.access(args.worker, os.X_OK) and all(k in binary for k in markers), "missing guarded candidate")
    del binary
    report["worker_sha256"] = digest(args.worker)
    if not args.scene.startswith("instanced"):
        args.ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        check(Path(args.ffmpeg).is_file(), "missing FFmpeg")
    if args.scene in ("dump", "midcut"):
        control = controls(args, report)
    queue = CheckedQueue(CONTEXT, args.out)
    with queue.take("lens72-" + args.scene) as ticket:
        ticket.memory = Watch(args.out, ticket, args.scene == "dump")
        if args.scene == "lens":
            for steps in (1, 4):
                frames = {key: movie(args, report, ticket, f"{steps}-{key}", key, steps, 16)
                          for key in LENSES}
                report["comparison"][str(steps)] = {
                    key + "_vs_hold": difference(frames[key], frames["hold"]) for key in ("step", "zoom")}
        elif args.scene == "dump":
            frame = movie(args, report, ticket, "1-dump", "zoom", 1, 16)
            report["comparison"] = {f"vs_{key}": difference(frame, ref) for key, ref in control.items()}
        elif args.scene == "visibility":
            wall, hidden, visible = (movie(args, report, ticket, tag, "visibility", 1, 4, (32, 24))
                                     for tag in ("wall", "hidden", "visible"))
            # Camera-only masking still allows indirect illumination. A
            # pixel match to the bare wall is not a valid acceptance gate.
            report["comparison"] = dict(nonblack={key: int(np.any(frame != 0, axis=2).sum())
                                                 for key, frame in (("wall", wall), ("hidden", hidden),
                                                                    ("visible", visible))},
                                        camera_visibility=bool(wall.any() and hidden.any() and not visible.any()))
        elif args.scene == "follow-cut":
            one, two, four = (movie(args, report, ticket, f"{s}-follow-cut", "follow-cut", s, 16)
                              for s in (1, 2, 4))
            report["comparison"] = dict(one_two=difference(one, two), one_four=difference(one, four),
                                        two_four=difference(two, four))
        elif args.scene == "midcut":
            one, four = (movie(args, report, ticket, f"{s}-midcut", "midcut", s, 16) for s in (1, 4))
            report["comparison"] = dict(one_zoom=difference(one, control["zoom"]),
                                        one_four=difference(one, four), four_zoom=difference(four, control["zoom"]))
        elif args.scene == "weight":
            three, two = (movie(args, report, ticket, f"{spp}spp", "weight", 2, spp, (100, 60))
                          for spp in (3, 2))
            report["comparison"] = difference(three, two)
        elif args.scene == "area":
            pair, single = (movie(args, report, ticket, key, "area", 0, 32, (80, 48), span)
                            for key, span in (("pair", "0:1"), ("single", "1:1")))
            a, b = (frame[20:28, 36:44] for frame in (pair, single))
            report["comparison"] = dict(full=difference(pair, single), patch=difference(a, b),
                                        xywh=[36, 20, 8, 8], pair_rgb8=a.mean(axis=(0, 1)).tolist(),
                                        single_rgb8=b.mean(axis=(0, 1)).tolist(),
                                        pre_temporal=stage_patch(args.out),
                                        caveat="Use pre_temporal for emitter checks. Display history may affect the movie.")
        else:
            report["comparison"] = mirror(args, report, ticket)
    report["status"] = "measured"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("artifacts", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--scene", choices=("lens", "dump", "midcut", "follow-cut", "visibility", "weight", "area", "instanced", "instanced-rest"), required=True)
    args = parser.parse_args()
    check(all(p.is_absolute() for p in (args.artifacts, args.inputs, args.out)), "use absolute paths")
    check_space(args.out.parent)
    args.out.mkdir()
    args.out = args.out.resolve()
    report = dict(scene=args.scene, status="pending", rows={}, comparison={})
    try:
        run(args, report)
    except BaseException as e:
        report.update(status="stopped", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        write(args.out / "result.json", report)
        print(report["status"], report.get("error", ""), report["comparison"], flush=True)


if __name__ == "__main__":
    main()
