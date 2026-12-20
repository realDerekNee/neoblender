"""One first-open preview with the two-level exporter and Metal backend.

Run from the first-frame checkout under the same GPU lease as new_scene.
The dependency is a *separate* build of explore/huge-scenes at BACKEND.
Never expand particle instances to fit the flat renderer. Both schedules use
the identical staged exporter and its full mesh, hair, materials and film.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import threading
import time

BACKEND = "0916b59356a41fce6c7fce14ab329a9307397cfb"
NAMES = {"spring": "spring", "junk-shop": "junk"}
HOST = Path(__file__).resolve()


def blender():
    import bpy
    import numpy as np

    directory = Path("bench/huge").resolve()
    sys.path.insert(0, str(directory))
    if sys.argv[-1] == "atlas":
        from material_pool import worker
        if bpy.data.filepath:
            raise RuntimeError("expected unused material host")
        print("NB_ATLAS_READY", flush=True)
        payload = json.loads(sys.stdin.readline())
        worker(payload["job"], payload["lane"])
        return
    from film_planes import open_film, unpack
    sys.path.insert(0, str(HOST.parent))
    from film_filter import develop

    if bpy.data.filepath:
        raise RuntimeError("needs an empty host")
    print("NB_HOST_READY", flush=True)
    request = json.loads(sys.stdin.readline())
    job = request["job"]
    out = Path(job["out"])
    sys.argv[:] = [str(directory / "instanced.py"), "--", json.dumps(job)]
    capture = runpy.run_path(sys.argv[0])
    if not capture["complete"]:
        raise RuntimeError("incomplete capture")
    if request.get("relocated") and bpy.utils.blend_paths(absolute=True, packed=False):
        raise ValueError("shared gzip source must be self-contained")
    sc = capture["sc"]
    w, h = sc.render.resolution_x, sc.render.resolution_y
    # Read only after a successful process exit, never on first file creation.
    token = sys.stdin.readline().strip()
    if token not in ("FILM", "SHARED"):
        raise RuntimeError("renderer failed")
    started = time.time_ns()
    with open_film(out / "preview-0.film", w, h) as film:
        pixels = unpack(film, w, h, job["spp"], [0])[0]
    if not np.isfinite(pixels).all():
        raise ValueError("invalid native film")
    filtering = time.time_ns()
    reconstruction = develop(pixels, bpy.app.binary_path, token == "SHARED")
    gain = float(sc.cycles.film_exposure)
    if not np.isfinite(gain) or gain < 0:
        raise ValueError("invalid film exposure")
    if gain != 1.:
        pixels[:, :, :3] *= gain
    filtered = time.time_ns()
    image = bpy.data.images.new("Combined", width=w, height=h, alpha=True, float_buffer=True)
    image.alpha_mode = "PREMUL"
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    # Same AgX display and disabled project compositor as the Cycles control.
    setting = sc.render.image_settings
    setting.file_format, setting.color_mode, setting.color_depth = "PNG", "RGB", "8"
    encode = time.time_ns()
    image.save_render(str(out / "first.png"), scene=sc)
    end = time.time_ns()
    print("SAVED", json.dumps(dict(width=w, height=h, saved_ns=end, pid=os.getpid(),
                                   exposure=sc.view_settings.exposure, film_exposure=gain, filter_info=reconstruction,
                                   readback_ms=(filtering-started)/1e6, denoiser="OIDN CPU",
                                   denoise_ms=(filtered-filtering)/1e6, encode_ms=(end-encode)/1e6,
                                   file_to_png_ms=(end-request["request_ns"])/1e6)), flush=True)


def result(path, tag="RESULT"):
    matches = [line.split(" ", 1)[1] for line in path.read_text().splitlines() if line.startswith(tag + " ")]
    row, = matches
    return json.loads(row)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        proc.wait()


def atlas_pool(stack, count, app, dest, env, backend):
    procs = []
    for lane in range(count):
        stream = stack.enter_context((dest / f"atlas-{lane}.log").open("w"))
        proc = stack.enter_context(subprocess.Popen(
            [*app, "--", "atlas"], cwd=backend, env=env, text=True, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
        stack.callback(stop, proc)
        procs.append((proc, stream))
    for proc, stream in procs:
        for line in proc.stdout:
            stream.write(line)
            if line.strip() == "NB_ATLAS_READY":
                break
        else:
            raise RuntimeError("could not start a material reader")
        drain = threading.Thread(target=shutil.copyfileobj, args=(proc.stdout, stream))
        drain.start()
        # The process must exit before joining its output reader.
        stack.callback(drain.join)
        stack.callback(stop, proc)
    return [proc for proc, _ in procs]


def record_progress(lines, output, start, checkpoints):
    """Timestamp emitted progress, without using the messages as fences."""
    for line in lines:
        if line.startswith("Ready for build "):
            checkpoints["build_ms"] = (time.time_ns() - start) / 1e6
        elif line.startswith("Ready to trace at "):
            checkpoints["trace_ms"] = (time.time_ns() - start) / 1e6
        elif line.startswith("RESULT "):
            checkpoints["result_ms"] = (time.time_ns() - start) / 1e6
        output.write(line)
        output.flush()


def preview(args):
    from resident import driver

    backend = args.backend.resolve(strict=True)
    if (backend / "revision.txt").read_text().strip() != BACKEND:
        raise ValueError("need the pinned two-level exporter and Metal build")
    binary = backend / "target/release/examples/instanced"
    exe_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(dest).free < 5 << 30:
        raise RuntimeError("need at least 5 GiB of temporary space")
    env = dict(os.environ, NB_MATERIAL_NODES="1", NB_PACK_IMAGES="1", NB_LARGE_ATLAS="1",
               RAYON_NUM_THREADS="6", NB_INSTANCED_ARCHIVES=str(backend / "target/first-frame-archives"),
               NB_CLAMP_INDIRECT="1", NB_PROJECT_STAGED="1",
               NB_EARLY_BOOTSTRAP=str(int(args.overlap)), NB_BENCH_STOP_ON_RESET="1")
    for key in ("NB_FILM_FD", "NB_FRAME_UPDATES", "NB_INSTANCED_PROFILE"):
        env.pop(key, None)
    threads = args.eval_threads
    if threads is None:
        threads = 6 if args.scene == "spring" else 1
    app = [driver.BLENDER, "-b", "--factory-startup", "-Y", "--disable-depsgraph-on-file-load",
           "-t", str(threads), "--python-exit-code", "2", "-P", HOST]
    with tempfile.TemporaryDirectory(dir=dest) as tmp, ExitStack() as resources:
        out = Path(tmp)
        log, gpu = dest / "capture.log", dest / "first.log"
        reader = None
        launch = time.time_ns()
        with log.open("w") as stream, gpu.open("w") as metal, subprocess.Popen(
                app, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, env=env, cwd=backend) as host:
            try:
                workers = atlas_pool(resources, args.workers, app, dest, env, backend)
                for line in host.stdout:
                    stream.write(line)
                    if line.strip() == "NB_HOST_READY":
                        break
                else:
                    raise RuntimeError("empty Blender failed to start")
                start = time.time_ns()
                src = Path("target/scenes", args.scene + ".blend").resolve(strict=True)
                native = None
                if args.native_source:
                    with src.open("rb") as file:
                        compressed = file.read(3) == b"\x1f\x8b\x08"
                    if compressed:
                        from shared_blend import expand_native
                        expanded = out / src.name
                        native = expand_native(src, expanded, start)
                        src = expanded
                job = dict(scene=NAMES[args.scene], blend=str(src), height=360, out=tmp, count=1,
                           pillow=str(args.pillow.resolve(strict=True)), spp=args.spp,
                           early=True, staged=True, bulk_mesh=True, precompile=not args.direct_manifest, workers=len(workers))
                for lane, proc in enumerate(workers):
                    proc.stdin.write(json.dumps(dict(job=job, lane=lane)) + "\n")
                    proc.stdin.flush()
                host.stdin.write(json.dumps(dict(job=job, request_ns=start, relocated=bool(native))) + "\n")
                host.stdin.flush()
                # Drain Blender's stdout in parallel with Metal. Large projects
                # can otherwise block on the pipe before their geometry fence.
                reader = threading.Thread(target=shutil.copyfileobj, args=(host.stdout, stream))
                reader.start()
                fence = out / ("begin" if args.overlap else "ready")
                while not fence.is_file():
                    if any(proc.poll() for proc in workers):
                        raise RuntimeError("material reader failed")
                    if host.poll() is not None or time.time_ns() - start > 85e9:
                        raise RuntimeError("capture failed before its fence")
                    time.sleep(.002)
                dispatch = time.time_ns()
                checkpoints = {}
                with subprocess.Popen([binary, out, str(args.spp), "42", "1", "preview"],
                                      cwd=backend, env=env, stdout=subprocess.PIPE,
                                      text=True, stderr=subprocess.STDOUT) as trace:
                    monitor = threading.Thread(target=record_progress, args=(trace.stdout, metal, start, checkpoints))
                    monitor.start()
                    try:
                        while trace.poll() is None:
                            if any(proc.poll() for proc in workers) or host.poll() is not None or time.time_ns() - start > 120e9:
                                raise RuntimeError("capture failed or timed out")
                            time.sleep(.002)
                        if trace.returncode:
                            raise RuntimeError("Metal failed, end the group")
                    finally:
                        if trace.poll() is None:
                            trace.terminate()
                        monitor.join()
                checkpoints["exit_ms"] = (time.time_ns() - start) / 1e6
                if any(proc.wait(timeout=15) for proc in workers):
                    raise RuntimeError("material reader failed")
                # A completed, validated trace selects the reconstruction mode.
                shared = args.phase_filter and result(gpu)["shared_filter"]
                checkpoints["develop_ms"] = (time.time_ns() - start) / 1e6
                host.stdin.write("SHARED\n" if shared else "FILM\n")
                host.stdin.flush()
                if host.wait(timeout=15):
                    raise RuntimeError("film conversion failed")
            finally:
                if host.poll() is None:
                    host.terminate()
                    host.wait()
                if reader is not None:
                    reader.join()
        data, capture, stats = result(log, "SAVED"), result(log), result(gpu)
        if (not stats["metal_rt"] or stats["spp"] != args.spp or stats["seed"] != 42
                or data["height"] != 360 or stats["width"] != data["width"]
                or capture["restored"] or capture["atlas"]["hits"]):
            raise ValueError("unexpected reuse or image settings")
        shutil.copyfile(out / "first.png", dest / "first.png")
        data.update(name=args.scene, overlap=args.overlap, shared_input=native, backend=BACKEND, executable=exe_hash,
                    evaluation_threads=threads, material_workers=len(workers), restored=bool(capture["restored"]),
                    direct_manifest=args.direct_manifest, phase_filter=args.phase_filter,
                    spp=args.spp, seeds=[42], capture=capture, metal=stats, checkpoints=checkpoints,
                    request_ns=start, startup_ms=(start-launch)/1e6, launch_metal_ms=(dispatch-start)/1e6)
        (dest / "first.json").write_text(json.dumps(data, indent=2))
        print("MEASURED", args.scene, args.overlap, round(data["file_to_png_ms"], 2), flush=True)


if __name__ == "__main__":
    if "bpy" in sys.modules:
        blender()
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("scene", choices=tuple(NAMES))
        p.add_argument("dest", type=Path)
        p.add_argument("--backend", type=Path, required=True)
        p.add_argument("--pillow", type=Path, required=True, help="Blender Python's compatible site-packages")
        p.add_argument("--overlap", action="store_true")
        p.add_argument("--eval-threads", type=int, choices=range(13), help="Blender graph threads, 0 selects auto")
        p.add_argument("--direct-manifest", action="store_true",
                       help="compile from the exact graph at the geometry fence, skipping the instance prepass")
        p.add_argument("--phase-filter", action="store_true",
                       help="decorrelate noisy shared camera samples before the final OIDN pass")
        p.add_argument("--native-source", action="store_true")
        p.add_argument("--workers", type=int, default=0, choices=range(4))
        p.add_argument("--spp", type=int, default=12, choices=range(1, 33))
        preview(p.parse_args())
