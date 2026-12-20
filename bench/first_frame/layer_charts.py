"""Adapter for first-frame UV workers in a cold, multi-view export."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chart_stream import manifest, PAGE, worker


def local_materials(bpy, sc, sky_cards):
    # Same restrictions as first-frame's production capture at 5258a25b.
    return not (bpy.data.libraries or sc.frame_current != 1 or sky_cards
                or (sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF")
                or any(m.animation_data or (m.node_tree and m.node_tree.animation_data)
                       for m in bpy.data.materials)
                or any(g.animation_data for g in bpy.data.node_groups))


class Charts(ExitStack):
    """Start the helpers while the main host still owns the complete graph."""

    def __init__(self):
        super().__init__()
        self.hosts = []
        self.mode = "serial"
        self.rows = []

    @staticmethod
    def stop(p):
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        if not p.stdin.closed:
            p.stdin.close()

    def start(self, bpy, sc, sky_cards, folder, height):
        if sc.render.use_simplify and sc.cycles.texture_limit_render != "OFF":
            return
        local = local_materials(bpy, sc, sky_cards)
        self.mode = "material" if local else "full"
        # The scene host handles the environment. As in first-frame, the
        # last slot is reserved for that work. Slots 0 and 1 get UV pages.
        for slot in range(2):
            log = folder / f"charts-{slot}.log"
            job = dict(chart_workers=3, world_worker=True, chart_slot=slot, render_graph_only=True,
                       bake_threads=2, height=height, out=str(folder), material_workers=local)
            cmd = [bpy.app.binary_path, "-b", "--factory-startup", "-Y", "-t", "2", "--python-exit-code", "2"]
            if not local:
                cmd.append(bpy.data.filepath)
            cmd.extend(["-P", str(Path(__file__).resolve()), "--", json.dumps(job), bpy.data.filepath])
            with log.open("xb") as f:
                p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=f, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, NB_BENCH_LAUNCH_NS=str(time.time_ns())))
            self.callback(self.stop, p)
            self.hosts.append((p, log))

    def submit(self, mats):
        if not self.hosts:
            return
        mats.append_specular()
        self.rows = [manifest(mats, i) for i in range((len(mats.tiles)+PAGE-1)//PAGE)]
        for row in self.rows:
            p, _ = self.hosts[row["page"] % 2]
            p.stdin.write((json.dumps(row, allow_nan=False)+"\n").encode())
        for p, _ in self.hosts:
            p.stdin.close()

    def finish(self, mats, result):
        if not self.hosts:
            return False
        times = []
        for slot, (p, log) in enumerate(self.hosts):
            if p.wait(timeout=180):
                raise RuntimeError(f"failed UV host {slot}, see {log}")
            records = [json.loads(line[7:]) for line in log.read_text(errors="replace").splitlines()
                       if line.startswith("RESULT ")]
            if len(records) != 1 or records[0]["tiles"] != sum(len(r["rows"]) for r in self.rows[slot::2]):
                raise ValueError("invalid UV worker receipt")
            times.append(records[0]["material_ms"])
        for i, row in enumerate(self.rows):
            if row != manifest(mats, i):
                raise ValueError("material inputs changed during chart render")
        result["chart_profile"] = dict(mode=self.mode, pages=len(self.rows), worker_ms=times)
        return True


if __name__ == "__main__":
    import bpy
    args = sys.argv[sys.argv.index("--") + 1:]
    if json.loads(args[0])["material_workers"]:
        from blender_host import load_materials
        load_materials(bpy, args[1])
    worker()
