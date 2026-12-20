"""Optional export of transparent holdout-only subsets of a full render layer.

Share evaluated bytes only within a still. If any active surface, light, hair
or instance range needs a different evaluation, use the original batch plan.
"""
from itertools import accumulate

from layer_batch import enabled_objects, signature


def candidate(scene, primary, target):
    if not scene.render.film_transparent:
        return False
    base, extra = signature(scene, primary), signature(scene, target)
    if len(base) != 5 or len(extra) != 5 or base[-1] != extra[-1] or not extra[3] < base[3]:
        return False
    src = set(enabled_objects(primary.layer_collection))
    dst = set(enabled_objects(target.layer_collection))
    if any(o.type in ("LIGHT", "CAMERA") or o.is_instancer for o in src - dst):
        return False
    # No change in true volume objects or an evaluated object's vertex modifiers
    # driven by a layer material/world override. Analytic boxes have their own table.
    if any(o.type == "VOLUME" for o in src | dst):
        return False
    return True


def reduce_spec(spec, members):
    if spec["curves"]:
        if not spec.get("path_hair") or any(row["object"] in members for row in spec["path_hair"]):
            return False
        for key in ("curve_material", "curve_shape", "path_hair", "points_per_strand"):
            spec.pop(key, None)
        spec["curves"] = 0
    records = spec["layer_blocks"]
    keep = [not row.pop("outside", False) for row in records]
    if not any(keep) or any(on and not (row["flags"] & 3) for on, row in zip(keep, records, strict=True)):
        return False
    # Preserve all instanced ranges and their stream indices. Only standalone
    # objects can be excluded on this path.
    assets = spec.get("instance_assets", [])
    if any(not all(keep[start:end]) for start, end in assets):
        return False
    prefix = list(accumulate(keep, initial=0))
    spec["instance_assets"] = [[prefix[a], prefix[b]] for a, b in assets]
    spec["source_blocks"] = spec["blocks"]
    spec["keep_blocks"] = keep
    spec["blocks"] = [x for x, on in zip(spec["source_blocks"], keep, strict=True) if on]
    spec["layer_blocks"] = [x for x, on in zip(records, keep, strict=True) if on]
    removed = sum(x[1] for x, on in zip(spec["source_blocks"], keep) if not on)
    spec["triangles"] -= removed
    if "expanded_triangles" in spec:
        spec["expanded_triangles"] -= removed
    return True
