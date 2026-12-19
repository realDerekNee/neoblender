"""Post-hoc localization, never an acceptance test. Project the moving mesh into the frozen camera."""

from pathlib import Path
import sys
import struct
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter, minimum_filter

p = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(p))
from grade11 import q, g, keys, read  # noqa: E402
from audit import write  # noqa: E402


def model():
    file = p / "review/tea.glb"
    assert q.sha(file) == read("inputs")["tea"]["inputs"]["scene.raw.glb"]
    raw = file.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + n])

    def array(idx):
        acc = doc["accessors"][idx]
        view = doc["bufferViews"][acc["bufferView"]]
        vector = acc["type"] == "VEC3"
        return np.frombuffer(
            raw,
            "<f4" if vector else "<u4",
            count=acc["count"] * (3 if vector else 1),
            offset=28 + n + view["byteOffset"],
        ).reshape(-1, 3)

    (node,) = [a for a in doc["nodes"] if "TrackedMesh" in a["name"]]
    (prim,) = doc["meshes"][node["mesh"]]["primitives"]
    vertices = array(prim["attributes"]["POSITION"])
    return vertices[:, [0, 2, 1]] * [1, -1, 1], array(prim["indices"])


def region(i, model):
    v, tri = model
    inp = read("inputs")["tea"]
    alpha = i / 239
    a, b, c, d = np.array(inp["track"])
    eye = a + (b - a) * alpha

    def unit(v):
        return v / np.linalg.norm(v)

    front = unit(c + (d - c) * alpha - eye)
    right = unit(np.cross(front, [0, 0, 1]))
    up = np.cross(right, front)
    local = v + np.array(inp["facts"]["translation"]) * alpha - eye
    f = 1920 * inp["facts"]["camera"]["lens_mm"] / 36
    screen = local @ np.stack((right, -up), axis=1) * f / (local @ front)[:, None] + [960, 540]
    # The cup is in front of the other props. This is the projected footprint,
    # not a segmentation of shadows, transmission, or second-hit contributions.
    xy = np.rint(screen - 0.5).astype("i")
    image = Image.new("L", (1920, 1080))
    d = ImageDraw.Draw(image)
    for item in xy[tri].reshape(-1, 6).tolist():
        d.polygon(item, fill=255)
    m = np.asarray(image) > 0
    inside = minimum_filter(m, 9)
    outer = maximum_filter(m, 9)
    near = maximum_filter(m, 161)
    return [inside, outer & ~inside, near & ~outer, ~near]


def report():
    shapes = model()
    notes = []
    loc = []
    for k in keys:
        cand = k + "-proposal" if (p / (k + "-proposal.mp4")).exists() else k
        refs = q.reference_reader(k, True)
        for i, (a, b) in enumerate(
            zip(g.frames(p / f"{k}-64.mp4"), g.frames(p / f"{cand}.mp4"), strict=True)
        ):
            if i not in refs:
                continue
            x, y, z = [g.assess6.luma(v.astype("f")) for v in (a, b, refs[i])]
            base = abs(x - z)
            new = abs(y - z)
            plus = new - base
            tiles = plus.reshape(27, 40, 48, 40).mean(axis=(1, 3))
            h, w = np.unravel_index(np.argmax(tiles), tiles.shape)
            loc.append(
                dict(
                    scene=k,
                    frame=i,
                    x=w * 40,
                    y=h * 40,
                    worst_tile_excess=float(tiles[h, w]),
                    q99_tile_excess=float(np.quantile(tiles, 0.99)),
                    pixels_over_8=int((plus > 8).sum()),
                    delta_mae=float(plus.mean()),
                )
            )
            if k != "tea":
                continue
            masks = region(i, shapes)
            assert sum(int(m.sum()) for m in masks) == 1920 * 1080
            for name, mask in zip(["cup", "contour", "near", "far"], masks, strict=True):
                notes.append(
                    dict(
                        frame=i,
                        area=name,
                        count=int(mask.sum()),
                        base=float(base[mask].sum(dtype="f8")),
                        candidate=float(new[mask].sum(dtype="f8")),
                        positive=float(np.maximum(plus[mask], 0).sum(dtype="f8")),
                    )
                )
    write("cup-frames.csv", notes)
    write("worst-tiles.csv", loc)
    rows = []
    for name in ["cup", "contour", "near", "far"]:

        def amount(key):
            return sum(a[key] for a in notes if a["area"] == name)

        count = amount("count")
        rows.append(
            dict(
                area=name,
                pixels=count / sum(a["count"] for a in notes),
                base=amount("base") / count,
                proposal=amount("candidate") / count,
                excess=(amount("candidate") - amount("base")) / count,
                net_share=(amount("candidate") - amount("base"))
                / sum(a["candidate"] - a["base"] for a in notes),
                positive_share=amount("positive") / sum(a["positive"] for a in notes),
            )
        )
    write("cup.csv", rows)


if __name__ == "__main__":
    report()
