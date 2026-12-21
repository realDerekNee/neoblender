"""Drive a resident instanced renderer from the Blender frame clock."""

import json
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np

import shared_film


class LiveFilm:
    def __init__(self, job, spec=None, *, combined_only=False):
        root = Path(__file__).resolve().parents[2]
        exe = root / "target/release/examples/instanced"
        self.folder = Path(job["source"])
        self.count = job["count"]
        self.w, self.h = job["width"], job["height"]
        self.stack = ExitStack()
        self.fd = None
        self.clean = None
        self.proc = None
        env = dict(os.environ, NB_LIVE_FILM="combined" if combined_only else "1")
        env.pop("NB_FILM_FD", None)
        env.pop("NB_DENOISED_FD", None)
        env.pop("NB_INSTANCED_GUIDES", None)
        self.guides = bool(job.get("guides"))
        if self.guides and not job.get("denoise"):
            raise ValueError("camera guides require Metal OIDN")
        if job.get("denoise") and not job.get("live_shared", True):
            raise ValueError("Metal OIDN needs a live shared film")
        try:
            if job.get("live_shared", True):
                if spec is None:
                    spec = json.loads((self.folder / "native.json").read_text())
                self.pixel_bytes = 64 if spec.get("camera_passes") else 48
                if (self.w, self.h) != (spec["width"], spec["height"]):
                    raise ValueError("live film dimensions")
                self.fd = self.stack.enter_context(shared_film.allocate(self.folder, 1, spec))
                env["NB_FILM_FD"] = str(self.fd)
                if job.get("denoise"):
                    self.clean = self.stack.enter_context(shared_film.allocate(self.folder, 1, spec, clean=True))
                    env.update(NB_DENOISED_FD=str(self.clean), NB_OIDN_DEVICE="metal")
                    if self.guides:
                        env["NB_INSTANCED_GUIDES"] = "1"
            self.proc = subprocess.Popen(
                [str(exe), str(self.folder), str(job["spp"]), str(job["seed"]),
                 str(self.count), "live"],
                env=env, pass_fds=tuple(fd for fd in (self.fd, self.clean) if fd is not None),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            )
            self._expect("READY")
        except BaseException:
            self.close()
            raise

    def _expect(self, message):
        line = self.proc.stdout.readline().strip()
        if line != message:
            self.close()
            raise RuntimeError(f"instanced expected {message!r}, got {line!r}")

    def frame(self, index):
        self.proc.stdin.write(f"FRAME {index}\n")
        self.proc.stdin.flush()
        self._expect(f"FILM {index}")
        # At FILM the GPU is fenced. Blender finishes consuming the only
        # slot before issuing another FRAME, even when multiple layers run.
        if self.fd is not None:
            return shared_film.reader(self.fd, self.w, self.h, 1, 0, self.pixel_bytes)
        from film_planes import open_film
        return open_film(self.folder / f"live-{index}.film", self.w, self.h)

    def combined(self, planes):
        """Only Image sees the filtered color. Preserve alpha, Noisy Image and data passes."""
        if self.clean is not None and 0 in planes:
            with shared_film.reader(self.clean, self.w, self.h, 1, 0, 12) as buf:
                planes[0][:, :, :3] = np.ndarray((self.h, self.w, 3), "<f4", buffer=buf)[::-1]

    def finish(self):
        output, _ = self.proc.communicate(timeout=30)
        if self.proc.returncode or not output.startswith("RESULT "):
            raise RuntimeError("incomplete live trace")
        result = json.loads(output[7:])
        if len(result["ms"]) != self.count:
            raise ValueError("incomplete live frame count")
        if self.clean is not None and (
            result.get("denoiser") != "metal_oidn" or len(result.get("denoise_ms", [])) != self.count
        ):
            raise ValueError("missing Metal OIDN frame data")
        if bool(result.get("denoise_guides")) != self.guides:
            raise ValueError("mismatched OIDN guide policy")
        result["shared_film"] = self.fd is not None
        self.close()
        return result

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
        self.stack.close()
