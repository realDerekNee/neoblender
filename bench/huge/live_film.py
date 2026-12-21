"""Drive a resident instanced renderer from the Blender frame clock."""

import json
import os
import subprocess
from pathlib import Path


class LiveFilm:
    def __init__(self, job):
        root = Path(__file__).resolve().parents[2]
        exe = root / "target/release/examples/instanced"
        self.folder = Path(job["source"])
        self.count = job["count"]
        self.proc = subprocess.Popen(
            [str(exe), str(self.folder), str(job["spp"]), str(job["seed"]),
             str(self.count), "live"],
            env=dict(os.environ, NB_LIVE_FILM="1"),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        self._expect("READY")

    def _expect(self, message):
        line = self.proc.stdout.readline().strip()
        if line != message:
            self.close()
            raise RuntimeError(f"instanced expected {message!r}, got {line!r}")

    def frame(self, index):
        self.proc.stdin.write(f"FRAME {index}\n")
        self.proc.stdin.flush()
        self._expect(f"FILM {index}")
        return self.folder / f"live-{index}.film"

    def finish(self):
        output, _ = self.proc.communicate(timeout=30)
        if self.proc.returncode or not output.startswith("RESULT "):
            raise RuntimeError("incomplete live trace")
        result = json.loads(output[7:])
        if len(result["ms"]) != self.count:
            raise ValueError("incomplete live frame count")
        return result

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
