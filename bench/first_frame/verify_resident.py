"""Verify that a streamed miss hands its full scene to a fresh-seed redraw."""
import argparse
import json
from pathlib import Path

from verify import difference, pixels


def check(root, cold, stream, draws, alternate=None):
    def meta(tag):
        row = json.loads((root / (tag + ".json")).read_text())
        if (row["tag"] != tag or row.get("edits") or row.get("ref") or not row["agx_exact"]
                or row["seeds"] != [row["seed"]] or row["device"] != "metal"):
            raise ValueError("expected a single unedited Metal render")
        return row

    def delta(a, b):
        return difference(pixels(root / (a + ".png")), pixels(root / (b + ".png")))[:2]

    base = meta(cold)
    first = meta(stream)
    if not (base.get("variant") and base.get("pipeline") and not base.get("cache_hit")
            and not base.get("resident") and not base.get("archive") and base.get("refinement")):
        raise ValueError("expected cold progressive render")
    if (not first.get("blender_pool") or not first.get("refinement") or not first.get("resident")
            or first["cache_hit"] or first["scene_resident"] or first["mip_size"] != base["mip_size"]):
        raise ValueError("expected streamed scene miss")
    initial, changed, final = [meta(tag) for tag in draws]
    if (any(row["seed"] != base["seed"] for row in (first, initial, final))
            or changed["seed"] == base["seed"]):
        raise ValueError("expected original, different, original seeds")
    for row in (initial, changed, final):
        if not (row["cache_hit"] and row["scene_resident"] and row["resident"]
                and row["open_id"] == first["open_id"] and not row.get("refinement")):
            raise ValueError("expected three renders on one retained scene")
    pairs = [(cold, stream), (cold + "-full", stream + "-full"), (cold + "-full", draws[0]),
             (cold + "-full", draws[2])]
    compare = [first, initial, changed, final]
    if alternate:
        control = meta(alternate)
        if (control["seed"] != changed["seed"] or control.get("resident")
                or control.get("refinement") or not control.get("cache_hit")):
            raise ValueError("expected an independent re-open with the different seed")
        compare.append(control)
        pairs.append((alternate, draws[1]))
    for row in compare:
        if any(row[k] != base[k] for k in ("name", "width", "height", "spp", "exposure", "denoiser")):
            raise ValueError("incompatible output settings")
    counts = {f"{a} vs {b}": delta(a, b)[1] for a, b in pairs}
    touched = delta(draws[0], draws[1])[1]
    if any(counts.values()) or not touched:
        raise ValueError(f"redraw mismatch or ineffective seed change {counts}, impact {touched}")
    return dict(different=counts, seed_impact=touched, open_id=first["open_id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cold")
    parser.add_argument("stream")
    parser.add_argument("draws", nargs=3)
    parser.add_argument("--alternate")
    args = parser.parse_args()
    print(json.dumps(check(**vars(args)), indent=2))
