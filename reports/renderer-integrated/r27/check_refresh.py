"""Verify Neo-only snapshot invalidation between unpacked R26 and R27 kits.

Use Python 3.12 with check_refresh.py R26_ROOT R27_ROOT. No Blender or assets.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import tempfile

before, after = [Path(z).resolve() for z in sys.argv[1:]]
old, new = [p / "bench/huge" for p in (before,after)]
sys.path.insert(0, str(new))
def load(directory):
    spec = importlib.util.spec_from_file_location("snapshot_cache",directory/"snapshot_cache.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

tools = [load(x) for x in (old,new)]
def tool_digest(parts):
    return hashlib.sha256(json.dumps(parts, separators=(",",":")).encode()).hexdigest()

def fingerprint(module, exe):
    seen = {}
    orig = module.digest
    def record(p):
        key = p.relative_to(Path(module.__file__).parent).as_posix() if p.is_relative_to(Path(module.__file__).parent) else p.name
        seen[key] = orig(p)
        return seen[key]
    module.digest = record
    try:
        fp = module.producer(exe)
        assert list(seen.values())==fp
    finally:
        module.digest = orig
    return seen

with tempfile.TemporaryDirectory() as root:
    root = Path(root)
    exe = root/"mock_blender"
    exe.write_bytes(b"constant mock executable for both fingerprints")
    a, b = [fingerprint(m,exe) for m in tools]
    assert list(a)==list(b)
    tangent = ["instanced.py", "render_tangent.py"]
    material = ["bridge/node_graph.py"]
    assert {k for k in a if a[k]!=b[k]}==set(tangent+material)
    mid = dict(a)
    mid.update({k:b[k] for k in tangent})
    # The first and second commits are the only ones touching these inputs.
    ids = [list(x.values()) for x in [a,mid,b]]
    base = root/"seed"
    base.mkdir()
    for f in ("native.json","images.json","controls.json","points.bin","corners.bin",
              "arcs.bin","channels.bin","roots.bin","instances.bin","attr0.rgba"):
        (base/f).write_bytes(f.encode())
    checks = {}
    for i,j in [(0,0),(0,1),(1,2),(0,2),(2,2)]:
        rec = dict(sha256="fixture", args=dict(action="capture",source="capture"),
                   sealed=tools[1].seal(base,"fixture",ids[i],[]))
        dest = root / f"pair{i}{j}"
        dest.mkdir()
        hit = tools[1].reopen(base,dest,rec,"fixture",ids[j])
        assert hit is (i==j) and bool(list(dest.iterdir()))==hit
        checks[f"{i}->{j}"] = "hit" if hit else "rejected"
    print(json.dumps(dict(test="Synthetic Neo stream seal/reopen. Fixed mock Blender identity. "
                           "0 = R26, 1 = first patch only, 2 = R27.",changes=[tangent,material],
                           mock_digests=[tool_digest(x) for x in ids],results=checks),indent=2))
