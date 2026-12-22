"""Drive a resident instanced renderer from the Blender frame clock."""

import json
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np

import shared_film


class LiveFilm:
    def __init__(self, job, spec=None):
        root = Path(__file__).resolve().parents[2]
        exe = root / "target/release/examples/instanced"
        self.folder = Path(job["source"])
        self.count = job["count"]
        self.w, self.h = job["width"], job["height"]
        self.stack = ExitStack()
        self.fd = None
        self.clean = None
        self.clean_ao = None
        self.proc = None
        self.distance_lights = None
        env = dict(os.environ, NB_LIVE_FILM="1")
        env.pop("NB_FILM_FD", None)
        env.pop("NB_DENOISED_FD", None)
        env.pop("NB_INSTANCED_GUIDES", None)
        env.pop("NB_INSTANCED_NOISY_GUIDES", None)
        env.pop("NB_INSTANCED_NOISE", None)
        env.pop("NB_DENOISED_AO_FD", None)
        env.pop("NB_INSTANCED_AO", None)
        # Preserve legacy callers that do not declare a pass set.
        passes = job.get("requested_passes")
        if passes is not None:
            env["NB_INSTANCED_AO"] = str(int(2 in passes))
        self.guides = bool(job.get("guides"))
        if self.guides:
            env.update(NB_OIDN_PREFILTER="accurate", NB_OIDN_QUALITY="high")
        if job.get("uniform"):
            if not self.guides:
                raise ValueError("uniform film requires albedo and normal guides")
            from release_policy import camera_env
            opts = camera_env(job.get("sampling_profile", {}), job["spp"])
            env.update({k: str(v) for k, v in opts.items()})
            env.update(NB_OIDN_VERIFY_GUIDES="1", NB_STILL_EXACT_GUIDES="0", HB_STILL_EXACT_GUIDES="0")
        if self.guides and not job.get("denoise"):
            raise ValueError("camera guides require Metal OIDN")
        if job.get("denoise") and not job.get("live_shared", True):
            raise ValueError("Metal OIDN needs a live shared film")
        try:
            if job.get("live_shared", True):
                if spec is None:
                    spec = json.loads((self.folder / "native.json").read_text())
                self.distance_lights = sum(v[1] != 0 for v in spec.get("lamp_ranges", []))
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
                        if passes is not None and 2 in passes:
                            self.clean_ao = self.stack.enter_context(
                                shared_film.allocate(self.folder, 1, spec, clean=True))
                            env["NB_DENOISED_AO_FD"] = str(self.clean_ao)
            self.proc = subprocess.Popen(
                [str(exe), str(self.folder), str(job["spp"]), str(job["seed"]),
                 str(self.count), "live"],
                env=env, pass_fds=tuple(fd for fd in (self.fd, self.clean, self.clean_ao) if fd is not None),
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
        """Replace only requested RGB values. Noisy Image and alpha stay independent."""
        for index, slot in ((0, self.clean), (2, self.clean_ao)):
            if slot is not None and index in planes:
                with shared_film.reader(slot, self.w, self.h, 1, 0, 12) as buf:
                    planes[index][:, :, :3] = np.ndarray((self.h, self.w, 3), "<f4", buffer=buf)[::-1]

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
        if self.guides and (result.get("noisy_guides") is not False
                            or result.get("guide_prefilter") != "accurate"
                            or result.get("guide_normal") != "camera_forward_z"):
            raise ValueError("mismatched camera guide prefilter policy")
        if bool(result.get("denoise_ao")) != (self.clean_ao is not None):
            raise ValueError("mismatched AO denoising policy")
        if self.distance_lights is not None and result.get("distance_lights", 0) != self.distance_lights:
            raise ValueError("distance-dependent light shader mismatch")
        result["shared_film"] = self.fd is not None
        self.close()
        return result

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
        self.stack.close()
