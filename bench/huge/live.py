"""Blender render callback for sequential full-graph Spring playback."""

import json
import os
import subprocess
import time
from pathlib import Path

import bpy

from film_planes import unpack
from shared_film import reader
from take_export import packets


class LiveEngine(bpy.types.RenderEngine):
    bl_idname = "NEO_LIVE"
    bl_label = "NeoBlender Live Take"
    bl_use_preview = False
    bl_use_postprocess = True

    def render(self, depsgraph):
        # A persistent Rust child owns the original scene's Metal resources.
        # The host publishes one frame at a time. The next request is also
        # the permission to overwrite the previous shared film.
        session = Playback.active
        if session is None or session.pending is None:
            raise RuntimeError("unexpected render callback")
        step, frame = session.pending
        if frame != depsgraph.scene.frame_current or self.test_break():
            raise RuntimeError("different frame or cancellation")
        child = session.child
        child.stdin.write(f"{step}\n")
        child.stdin.flush()
        if child.stdout.readline() != f"FILM {step}\n":
            raise RuntimeError("film not ready")
        session.ready = time.perf_counter_ns()
        w, h = session.dims
        rgba = unpack(session.buffer, w, h, session.spp, [0])[0]
        result = self.begin_result(0, 0, w, h)
        try:
            combined = result.layers[0].passes["Combined"]
            combined.rect.foreach_set(rgba.ravel())
        except BaseException:
            self.end_result(result, cancel=True)
            raise
        self.end_result(result)
        session.delivered = time.perf_counter_ns()
        session.pending = None


class Playback:
    active = None

    def __init__(self, scene, root, track, job, dest):
        if Playback.active is not None or not job["skeletal"]:
            raise ValueError("one skeletal take per engine")
        base = Path(job["snapshot"])
        spec = json.loads((base / "native.json").read_text())
        self.dims = (spec["width"], spec["height"])
        out = dest / "updates"
        out.mkdir()
        self.steps = packets(base, out, scene, root, track, live=True)
        self.assets = next(self.steps)
        self.spp = job["upper"]
        fd = job["film_fd"]
        self.buffer = reader(fd, *self.dims, 1, 0)
        env = dict(
            os.environ,
            NB_MATERIAL_NODES="1",
            NB_PACK_IMAGES="1",
            NB_LARGE_ATLAS="1",
            NB_CLAMP_INDIRECT="1",
            NB_FILM_FD=str(fd),
            NB_FRAME_UPDATES=str(out),
            NB_INSTANCED_LIVE="1",
        )
        if job["lower"]:
            env["NB_INSTANCED_MIN_SPP"] = str(job["lower"])
        args = [
            job["binary"],
            base,
            str(self.spp),
            str(job["seed"]),
            str(len(job["take"])),
            "live",
        ]
        self.pending = None
        self.packets = []
        with (dest / "metal.log").open("w") as log:
            self.child = subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                pass_fds=(fd,),
                env=env,
                stderr=log,
            )
        Playback.active = self
        bpy.utils.register_class(LiveEngine)
        scene.render.engine = LiveEngine.bl_idname

    def prepare(self, step, frame):
        if self.pending is not None or len(self.packets) != step:
            raise RuntimeError("missed or repeated callback")
        packet = next(self.steps)
        if packet["frame"] != frame or packet["step"] != step:
            raise RuntimeError("packet out of order")
        self.packets.append(packet)
        self.pending = (step, frame)

    def verify(self, step, end):
        if self.pending is not None or self.delivered > end:
            raise RuntimeError("missing Blender result")
        return {"film_ready": self.ready, "delivered": self.delivered}

    def close(self, scene):
        self.child.stdin.close()
        line = self.child.stdout.readline()
        if self.child.wait(timeout=30) or not line.startswith("RESULT "):
            raise RuntimeError("incomplete Metal session")
        renderer = json.loads(line[7:])
        self.buffer.close()
        scene.render.engine = "CYCLES"
        bpy.utils.unregister_class(LiveEngine)
        Playback.active = None
        return {"renderer": renderer, "packets": self.packets, "assets": self.assets}
