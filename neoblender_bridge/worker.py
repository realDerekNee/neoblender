#!/usr/bin/env python3
"""Persistent Headless Blender 5.3 Unix-Socket JSON-RPC Daemon.

Supports launching via BOTH:
  1. Standalone headless `bpy` Python interpreter:
       python neoblender_bridge/worker.py --socket /tmp/neoblender.sock
  2. Full Blender CLI executable:
       blender --background --factory-startup --python neoblender_bridge/worker.py -- --socket /tmp/neoblender.sock

Protocol:
  Newline-delimited JSON-RPC over AF_UNIX stream socket.
  Request:  {"id": 1, "method": "ping", "params": {...}}\n
  Response: {"id": 1, "ok": true, "result": {...}}\n
        or  {"id": 1, "ok": false, "error": "..."}\n
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, Optional

# Ensure sibling modules (compiler.py, inspector.py) are always importable
_BRIDGE_DIR = os.path.dirname(os.path.abspath(__file__))
if _BRIDGE_DIR not in sys.path:
    sys.path.insert(0, _BRIDGE_DIR)

import bpy
import mathutils

import compiler
import inspector


_START_TIME = time.monotonic()
_SHOULD_STOP = False
_SOCKET_PATH = ""


def _parse_args(argv: list[str]) -> argparse.Namespace:
    # Support both `blender ... --python worker.py -- --socket X` and `python worker.py --socket X`
    if "--" in argv:
        idx = argv.index("--")
        cli_args = argv[idx + 1 :]
    else:
        cli_args = argv[1:]

    parser = argparse.ArgumentParser(description="NeoBlender persistent Blender 5.3 worker daemon")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--socket",
        help="Path to Unix domain socket to bind",
    )
    mode.add_argument(
        "--oneshot",
        nargs=2,
        metavar=("REQUEST_JSON", "RESPONSE_JSON"),
        help="Serve exactly one JSON-RPC request read from a file, write the response file and exit "
        "(no socket; used where sandboxes forbid local sockets or a resident daemon)",
    )
    return parser.parse_args(cli_args)


def _load_scene_param(params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    scene_json_path = params.get("scene_json_path")
    if scene_json_path:
        with open(scene_json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    scene_obj = params.get("scene")
    if scene_obj is not None:
        return scene_obj
    return None


def _resolve_engine_id(engine_name: str) -> str:
    key = (engine_name or "cycles").strip().lower()
    if key == "cycles":
        return "CYCLES"
    if key in ("eevee", "eevee_next", "blender_eevee", "blender_eevee_next"):
        # Probe available identifier (Blender 5.x uses BLENDER_EEVEE; Blender 4.2-4.5 used BLENDER_EEVEE_NEXT)
        scene = bpy.context.scene
        for candidate in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            try:
                scene.render.engine = candidate
                return candidate
            except Exception:
                continue
        return "BLENDER_EEVEE"
    if key in ("workbench", "blender_workbench"):
        return "BLENDER_WORKBENCH"
    raise ValueError(f"Unsupported render engine: {engine_name!r}")


def _configure_render_settings(
    scene: bpy.types.Scene,
    engine: str,
    width: int,
    height: int,
    samples: int,
) -> tuple[str, str]:
    engine_id = _resolve_engine_id(engine)
    scene.render.engine = engine_id
    scene.render.resolution_x = max(16, int(width))
    scene.render.resolution_y = max(16, int(height))
    scene.render.resolution_percentage = 100

    device_label = "GPU"
    if engine_id == "CYCLES":
        device_label = compiler.configure_cycles_device(scene, prefer_gpu=True)
        scene.cycles.samples = max(1, int(samples))
    elif engine_id in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        if hasattr(scene, "eevee"):
            if hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = max(1, int(samples))
            if hasattr(scene.eevee, "use_raytracing"):
                scene.eevee.use_raytracing = True
        device_label = "EEVEE_GPU"
    elif engine_id == "BLENDER_WORKBENCH":
        device_label = "WORKBENCH"

    return engine_id, device_label


# ---------------------------------------------------------------------------
# RPC Method Handlers
# ---------------------------------------------------------------------------


def _handle_ping(_params: Dict[str, Any]) -> Dict[str, Any]:
    scene = bpy.context.scene
    gpu_info = compiler.detect_gpu_info()
    return {
        "blender_version": bpy.app.version_string,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "gpu_available": gpu_info["gpu_available"],
        "gpu_backend": gpu_info["gpu_backend"],
        "gpu_devices": gpu_info["gpu_devices"],
        "uptime_s": round(time.monotonic() - _START_TIME, 3),
        "pid": os.getpid(),
        "active_scene": {
            "objects": len(bpy.data.objects),
            "meshes": len(bpy.data.meshes),
            "materials": len(bpy.data.materials),
            "rigs": len(bpy.data.armatures),
            "actions": len(bpy.data.actions),
            "frame_range": [int(scene.frame_start), int(scene.frame_end)],
        },
    }


def _handle_compile_scene(params: Dict[str, Any]) -> Dict[str, Any]:
    scene_dict = _load_scene_param(params)
    if scene_dict is None:
        raise ValueError("compile_scene requires 'scene' or 'scene_json_path'")
    out_blend = params.get("out_blend")
    return compiler.compile_scene(scene_dict, out_blend=out_blend)


def _handle_render_still(params: Dict[str, Any]) -> Dict[str, Any]:
    scene_dict = _load_scene_param(params)
    if scene_dict is not None:
        compiler.compile_scene(scene_dict, out_blend=params.get("out_blend"))

    out_png = params.get("out_png")
    if not out_png:
        raise ValueError("render_still requires 'out_png'")
    abs_png = os.path.abspath(out_png)
    parent = os.path.dirname(abs_png)
    if parent:
        os.makedirs(parent, exist_ok=True)

    scene = bpy.context.scene
    if scene.camera is None:
        raise RuntimeError("Active scene has no camera configured for rendering")

    engine = str(params.get("engine", "cycles"))
    width = int(params.get("width", 1024))
    height = int(params.get("height", 768))
    samples = int(params.get("samples", 32))
    frame = int(params.get("frame", scene.frame_start))

    engine_id, device_label = _configure_render_settings(scene, engine, width, height, samples)

    img_settings = scene.render.image_settings
    if hasattr(img_settings, "media_type"):
        img_settings.media_type = "IMAGE"
    img_settings.file_format = "PNG"
    img_settings.color_mode = "RGBA"
    scene.render.use_file_extension = True
    scene.render.filepath = abs_png
    scene.frame_set(frame)

    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    render_ms = (time.perf_counter() - t0) * 1000.0

    # Blender occasionally appends .png if filepath didn't end with .png
    final_path = abs_png
    if not os.path.isfile(final_path) and os.path.isfile(final_path + ".png"):
        os.replace(final_path + ".png", final_path)

    size_bytes = os.path.getsize(final_path) if os.path.isfile(final_path) else 0
    return {
        "out_png": final_path,
        "render_ms": round(render_ms, 2),
        "device": device_label,
        "engine": engine_id,
        "width": scene.render.resolution_x,
        "height": scene.render.resolution_y,
        "samples": samples,
        "frame": frame,
        "bytes": size_bytes,
    }


def _handle_render_animation(params: Dict[str, Any]) -> Dict[str, Any]:
    scene_dict = _load_scene_param(params)
    if scene_dict is not None:
        compiler.compile_scene(scene_dict, out_blend=params.get("out_blend"))

    out_mp4 = params.get("out_mp4")
    if not out_mp4:
        raise ValueError("render_animation requires 'out_mp4'")
    abs_mp4 = os.path.abspath(out_mp4)
    parent = os.path.dirname(abs_mp4)
    if parent:
        os.makedirs(parent, exist_ok=True)

    scene = bpy.context.scene
    if scene.camera is None:
        raise RuntimeError("Active scene has no camera configured for rendering")

    engine = str(params.get("engine", "cycles"))
    width = int(params.get("width", 1024))
    height = int(params.get("height", 768))
    samples = int(params.get("samples", 24))
    start_frame = int(params.get("start_frame", scene.frame_start))
    end_frame = max(start_frame, int(params.get("end_frame", scene.frame_end)))
    fps = float(params.get("fps", float(scene.render.fps) / max(1e-6, float(scene.render.fps_base))))

    # H.264 requires even dimensions
    if width % 2 != 0:
        width += 1
    if height % 2 != 0:
        height += 1

    engine_id, device_label = _configure_render_settings(scene, engine, width, height, samples)
    frame_count = end_frame - start_frame + 1

    t0 = time.perf_counter()
    ffmpeg_bin = shutil.which("ffmpeg")

    if ffmpeg_bin:
        # Render PNG frame sequence to temp dir, then encode crisp H.264 MP4 via ffmpeg
        img_settings = scene.render.image_settings
        if hasattr(img_settings, "media_type"):
            img_settings.media_type = "IMAGE"
        img_settings.file_format = "PNG"
        img_settings.color_mode = "RGB"

        with tempfile.TemporaryDirectory(prefix="hb_anim_") as tmp_dir:
            for idx, frame in enumerate(range(start_frame, end_frame + 1)):
                scene.frame_set(frame)
                frame_png = os.path.join(tmp_dir, f"frame_{idx:05d}.png")
                scene.render.filepath = frame_png
                bpy.ops.render.render(write_still=True)

            cmd = [
                ffmpeg_bin,
                "-y",
                "-framerate",
                f"{fps:.4f}",
                "-i",
                os.path.join(tmp_dir, "frame_%05d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                abs_mp4,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg encoding failed ({proc.returncode}): {proc.stderr[-500:]}")
    else:
        # Fallback: Blender built-in FFmpeg output
        img_settings = scene.render.image_settings
        if hasattr(img_settings, "media_type"):
            img_settings.media_type = "VIDEO"
        img_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.frame_start = start_frame
        scene.frame_end = end_frame
        scene.render.filepath = abs_mp4
        bpy.ops.render.render(animation=True)

    render_ms = (time.perf_counter() - t0) * 1000.0
    size_bytes = os.path.getsize(abs_mp4) if os.path.isfile(abs_mp4) else 0
    return {
        "out_mp4": abs_mp4,
        "frames": frame_count,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "fps": round(fps, 4),
        "render_ms": round(render_ms, 2),
        "device": device_label,
        "engine": engine_id,
        "bytes": size_bytes,
    }


def _handle_inspect_blend(params: Dict[str, Any]) -> Dict[str, Any]:
    blend_path = params.get("blend_path")
    export_glb = params.get("export_glb")
    object_name = params.get("object_name")
    if blend_path:
        return inspector.inspect_blend(
            blend_path=blend_path,
            export_glb=export_glb,
            object_name=object_name,
        )
    return inspector.inspect_current_scene(
        export_glb=export_glb,
        object_name=object_name,
    )


def _handle_exec_bpy(params: Dict[str, Any]) -> Dict[str, Any]:
    code = params.get("code")
    if not isinstance(code, str):
        raise ValueError("exec_bpy requires string 'code'")
    out_blend = params.get("out_blend")

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    ns: Dict[str, Any] = {
        "__name__": "__neoblender_exec__",
        "bpy": bpy,
        "mathutils": mathutils,
        "math": math,
        "scene": bpy.context.scene,
    }

    t0 = time.perf_counter()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        exec(compile(code, "<exec_bpy>", "exec"), ns, ns)
    exec_ms = (time.perf_counter() - t0) * 1000.0

    saved_blend: Optional[str] = None
    if out_blend:
        abs_out = os.path.abspath(out_blend)
        parent = os.path.dirname(abs_out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=abs_out)
        saved_blend = abs_out

    return {
        "stdout": stdout_buf.getvalue(),
        "stderr": stderr_buf.getvalue(),
        "out_blend": saved_blend,
        "exec_ms": round(exec_ms, 2),
    }


def _handle_shutdown(_params: Dict[str, Any]) -> Dict[str, Any]:
    global _SHOULD_STOP
    _SHOULD_STOP = True
    return {"status": "shutting_down"}


_HANDLERS = {
    "ping": _handle_ping,
    "compile_scene": _handle_compile_scene,
    "render_still": _handle_render_still,
    "render_animation": _handle_render_animation,
    "inspect_blend": _handle_inspect_blend,
    "exec_bpy": _handle_exec_bpy,
    "shutdown": _handle_shutdown,
}


def _dispatch(raw_line: str) -> Dict[str, Any]:
    req_id: Any = None
    try:
        req = json.loads(raw_line)
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("'params' must be a JSON object")
        handler = _HANDLERS.get(method)
        if handler is None:
            raise ValueError(f"Unknown JSON-RPC method: {method!r}")
        result = handler(params)
        return {"id": req_id, "ok": True, "result": result}
    except Exception as exc:
        tb = traceback.format_exc(limit=8)
        return {
            "id": req_id,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}\n{tb}",
        }


def _cleanup_socket() -> None:
    if _SOCKET_PATH and os.path.exists(_SOCKET_PATH):
        try:
            os.unlink(_SOCKET_PATH)
        except OSError:
            pass


def _signal_handler(_signum: int, _frame: Any) -> None:
    global _SHOULD_STOP
    _SHOULD_STOP = True


def serve(socket_path: str) -> None:
    global _SOCKET_PATH, _SHOULD_STOP
    _SOCKET_PATH = os.path.abspath(socket_path)
    parent = os.path.dirname(_SOCKET_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    _cleanup_socket()

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(_SOCKET_PATH)
    server.listen(16)
    server.settimeout(0.5)

    sys.stderr.write(
        f"[neoblender-blender] Blender {bpy.app.version_string} daemon listening on {_SOCKET_PATH} (pid={os.getpid()})\n"
    )
    sys.stderr.flush()

    try:
        while not _SHOULD_STOP:
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                if _SHOULD_STOP:
                    break
                raise

            with conn:
                rfile = conn.makefile("r", encoding="utf-8", buffering=1024 * 1024)
                wfile = conn.makefile("w", encoding="utf-8", buffering=1024 * 1024)
                try:
                    for line in rfile:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        resp = _dispatch(stripped)
                        wfile.write(json.dumps(resp, separators=(",", ":")) + "\n")
                        wfile.flush()
                        if _SHOULD_STOP:
                            break
                finally:
                    try:
                        wfile.close()
                    except Exception:
                        pass
                    try:
                        rfile.close()
                    except Exception:
                        pass
    finally:
        try:
            server.close()
        except Exception:
            pass
        _cleanup_socket()
        sys.stderr.write("[neoblender-blender] daemon exited cleanly\n")
        sys.stderr.flush()


def serve_oneshot(request_path: str, response_path: str) -> None:
    with open(request_path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    resp = _dispatch(raw)
    tmp = response_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(resp, separators=(",", ":")) + "\n")
    os.replace(tmp, response_path)


def main() -> None:
    args = _parse_args(sys.argv)
    if args.oneshot:
        serve_oneshot(args.oneshot[0], args.oneshot[1])
    else:
        serve(args.socket)


if __name__ == "__main__":
    main()
