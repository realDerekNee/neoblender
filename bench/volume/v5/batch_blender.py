"""Short leases with independent, unchanged v2 batches. Never span a half.
A second batch is allowed only while there is room under the watchdog.
Every batch still renders its own 2-sample baseline and outputs its real EXR.
"""

from pathlib import Path
import sys, runpy, time, json, shutil, os
import bpy

src, dst, w, n, i, total = sys.argv[sys.argv.index("--") + 1 :]
start = time.monotonic()
i, total = int(i), int(total)
original = sys.argv[:]
for j in range(i, min(total, i + 4)):
    # On a shared disk do not start another full-float frame near capacity.
    reserve = max(8, int(os.getenv("NB_VOLUME_RESERVE_GIB", "12")))
    if shutil.disk_usage(dst).free < reserve * (1 << 30):
        if j > i:
            break
        raise RuntimeError("Shared disk low, resume from the last completed seed")
    then = time.monotonic()
    if j > i:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    sys.argv = original[:-2] + [str(j), str(total)]
    runpy.run_path(str(Path(__file__).parent.parent / "v2/ref_blender.py"), run_name="__main__")
    now = time.monotonic()
    if (j + 1) % 4 == 0 or now - start + 1.08 * (now - then) > 44:
        break
# lease.run bases its cooldown on the final V2JSON message.
print("V2JSON " + json.dumps(dict(seconds=time.monotonic() - start, lease=True)), flush=True)
