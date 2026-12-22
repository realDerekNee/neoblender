"""Pack a blend_to_web.py output folder for serving: meshopt-compressed glTF (gltfpack), WebP lightmaps
(cwebp), and the loading stages a viewer walks through.

    python3 interop/web/pack.py <blend_to_web --out folder> <dest folder> [--gltfpack path] [--fine-light]

--fine-light: the lightmap nearly lossless, for dark interiors.

scene.json gains `stages`: the first is what the viewer needs before it lets anyone touch the scene (the
preview when there is one), the last is the full scene. Each lists its files and byte total.
"""
import json, os, shutil, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glb_grid import regrid_file  # noqa: E402

src, dest = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
gltfpack = sys.argv[sys.argv.index("--gltfpack") + 1] if "--gltfpack" in sys.argv else "gltfpack"
NEAR_LOSSLESS = "--fine-light" in sys.argv
os.makedirs(dest, exist_ok=True)
info = json.load(open(os.path.join(src, "scene.json")))


grids = {}


def pack_glb(name_in, name_out):
    # Quantized positions (16 bit) and normals, float UVs (quantized UVs move into per-texture transforms,
    # which a separately loaded lightmap would miss); keep node names (the viewer matches animated objects
    # by name), materials and extras; animation keys as exported (-af 0: no resampling, which moved fast
    # rotations off their frames). Textures stay WebP as Blender wrote them.
    # -kv: a plain-colour material uses no UVs in the glTF, and gltfpack dropped them with the only way to the
    # lightmap (Cozy Kitchen: 1,179 of 2,134 parts, its walls and floor among them, had no light).
    # First, each mesh on a grid that suits its size, and no triangles without area (glb_grid.py).
    grid = os.path.join(dest, "_grid.glb")
    grids[name_out] = regrid_file(os.path.join(src, name_in), grid, 16)
    try:
        subprocess.run([gltfpack, "-i", grid, "-o", os.path.join(dest, name_out),
                        "-cc", "-kn", "-km", "-ke", "-kv", "-vp", "16", "-vtf", "-vn", "10", "-af", "0"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        os.remove(grid)


def webp(name_in, name_out, width=None):
    # Light in a dark room has few steps to its colours, and lossy WebP keeps one for every four texels: Italian
    # Flat's walls showed squares of pink and green. Nearly lossless takes ten times the bytes (3.4 MB for 4096 px),
    # the first view's small copy stays lossy.
    fine = NEAR_LOSSLESS and not width
    args = ["cwebp", "-quiet", "-m", "6", *(("-near_lossless", "40") if fine else ("-q", "86", "-sharp_yuv"))]
    if width:
        args += ["-resize", str(width), "0"]
    subprocess.run(args + [os.path.join(src, name_in), "-o", os.path.join(dest, name_out)], check=True)


pack_glb("scene.raw.glb", "scene.glb")
full = {"glb": "scene.glb"}
preview = None
if os.path.exists(os.path.join(src, "preview.raw.glb")):
    pack_glb("preview.raw.glb", "preview.glb")
    preview = {"glb": "preview.glb"}
lm = info.get("lightmap")
if lm:
    # Several atlas pages: one lightmap each (objects name their page in the glTF extras, `nb_page`).
    srcs = lm.get("pages") or [lm["file"]]
    names = [os.path.splitext(f)[0] for f in srcs]
    for f, n in zip(srcs, names):
        webp(f, n + ".webp")
        if preview:
            webp(f, n + ".preview.webp", 1024)
    full["lightmap"] = names[0] + ".webp"
    if preview:
        preview["lightmap"] = names[0] + ".preview.webp"
    if len(srcs) > 1:
        full["lightmaps"] = [n + ".webp" for n in names]
        if preview:
            preview["lightmaps"] = [n + ".preview.webp" for n in names]
        lm["pages"] = full["lightmaps"]
    lm["file"] = names[0] + ".webp"
sky = info["world"].get("sky")
if sky:
    for f in (sky["file"], sky["preview"]):
        shutil.copyfile(os.path.join(src, f), os.path.join(dest, f))
    full["sky"] = sky["file"]
    if preview:
        preview["sky"] = sky["preview"]
tri = info.get("triplanar") or {}
if tri:
    os.makedirs(os.path.join(dest, "tex"), exist_ok=True)
for spec in tri.values():
    shutil.copyfile(os.path.join(src, spec["file"]), os.path.join(dest, spec["file"]))
for name in ("probe.hdr", "world.hdr", "world_light.hdr", "tonemap.png"):
    if os.path.exists(os.path.join(src, name)):
        shutil.copyfile(os.path.join(src, name), os.path.join(dest, name))
info.pop("log", None)

size = lambda f: os.path.getsize(os.path.join(dest, f))  # noqa: E731
common = ["probe.hdr"] + ([] if sky else ["world.hdr"])  # the background: sky image, else the world map
if info.get("tonemap"):
    common.append(info["tonemap"]["file"])  # Blender's colour management, before the first frame
stages = []
tri_files = sorted({spec["file"] for spec in tri.values()})
for st in ([preview] if preview else []) + [full]:
    files = sorted({v for k, v in st.items() if k != "lightmaps"} | set(st.get("lightmaps", []))) + tri_files
    stages.append({**st, "bytes": sum(size(f) for f in files)})
info["stages"] = stages
info["first_bytes"] = stages[0]["bytes"] + sum(size(f) for f in common)
with open(os.path.join(dest, "scene.json"), "w") as f:
    json.dump(info, f, separators=(",", ":"))
info["first_bytes"] += size("scene.json")
with open(os.path.join(dest, "scene.json"), "w") as f:
    json.dump(info, f, separators=(",", ":"))
total = sum(size(f) for f in os.listdir(dest) if not f.startswith("."))
print(json.dumps({"dest": dest, "stages": stages, "first_bytes": info["first_bytes"], "total": total,
                  "grid": grids}))
