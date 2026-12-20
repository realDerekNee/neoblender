"""Blender-side checks of the evaluated transport exported by R8. No writes to the projects."""

import sys, json, hashlib
from pathlib import Path
import bpy

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.cycles_settings import read_cycles
from neoblender_bridge.compiler import volume_transport, configure_render_look

out = Path(sys.argv[sys.argv.index("--") + 1])
out.mkdir(parents=True, exist_ok=True)
old = json.loads(Path("target/vol8/saved.json").read_text())
for name, row in old.items():
    src = Path(row["path"])
    assert hashlib.sha256(src.read_bytes()).hexdigest() == row["sha256"]
    assert "FINISHED" in bpy.ops.wm.open_mainfile(
        filepath=str(src.resolve()), load_ui=False, use_scripts=False
    )
    scene = bpy.context.scene
    settings = read_cycles(scene)
    assert len(settings) == 12 and settings == {k: row["cycles"][k] for k in settings}
    frames = [36] if name == "crescent" else list(range(1, 57, 5)) + [60]
    for i in frames:
        scene.frame_set(i)
        assert read_cycles(scene) == settings, (name, i)
    (out / (name + ".json")).write_text(json.dumps(dict(cycles=settings), indent=2) + "\n")
    print("R8 RNA", name, len(frames), settings, flush=True)

# Test the effective RNA, including an authored zero on an external base.
sc = bpy.context.scene
for ext, env, over, expected in [
    (False, 2, None, 2),
    (False, 2, 0, 0),
    (False, 0, 2, 2),
    (True, 0, None, 3),
    (True, 2, 0, 0),
    (True, 0, 2, 2),
]:
    sc.cycles.volume_bounces = 3
    data = dict(
        environment=dict(volume_bounces=env), cycles={} if over is None else dict(volume_bounces=over)
    )
    configure_render_look(sc, volume_transport(data, ext), preserve=ext)
    assert sc.cycles.volume_bounces == expected, (data, ext, sc.cycles.volume_bounces, expected)
print("R8 six volume overrides OK", flush=True)
