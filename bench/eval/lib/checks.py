"""Task-specific checks evaluated on unified Facts (see facts.py). Each returns (passed, detail).

Check types (task.json "checks"):
  material      object containing point `at` (rest frame, smallest AABB wins) has material values in range
  light         at least one light matches type / position / aim / energy
  light_count   number of lights (optionally of one type) in [min, max]
  camera        active camera at `frame`: position within tol, aimed at `look_at` within angle tol, lens range
  animated      some keyframed track ends at or after `end_frame_min`
  rig           an armature/rig with >= min_bones bones
  bone_tip      at `frame`, some bone tail lies within tol of `position`
  object_near   object containing `rest_point` at the rest frame has its AABB center at `frame` within tol
  object_touches  same object's AABB at `frame` comes within tol of `position` (e.g. a gripper reaching a target)
Colors: hex in the prompt; the candidate passes if its base color matches either the linear (correct)
or the sRGB (common bpy mistake) interpretation within `color_tol` (max channel abs diff).
"""

import numpy as np

from . import voxel


def _srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def hex_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def _in(v, rng):
    return v is not None and rng[0] - 1e-9 <= v <= rng[1] + 1e-9


def _object_at(frame, p):
    p = np.asarray(p, dtype=np.float64)
    best, best_vol = None, None
    for name, V, F in frame["meshes"]:
        if len(V) == 0 or voxel.is_ground(V):
            continue
        lo, hi = V.min(axis=0), V.max(axis=0)
        if np.all(p >= lo - 1e-6) and np.all(p <= hi + 1e-6):
            vol = float(np.prod(np.maximum(hi - lo, 1e-6)))
            if best is None or vol < best_vol:
                best, best_vol = (name, V, F), vol
    return best


def _angle_deg(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(a.dot(b) / (na * nb), -1, 1))))


def check_material(fx, c, rest):
    hit = _object_at(fx.frame(rest), c["at"])
    if hit is None:
        return False, f"no object contains {c['at']}"
    m = fx.material_of(hit[0])
    if not m or m.get("name") is None:
        return False, f"{hit[0]}: no material"
    fails = []
    for key in ("metallic", "roughness", "transmission", "emission_strength", "ior", "alpha", "clearcoat"):
        if key in c:
            v = m.get(key)
            v = float(v) if v is not None else None
            if not _in(v, c[key]):
                fails.append(f"{key}={v} not in {c[key]}")
    if "base_color" in c:
        want = hex_rgb(c["base_color"])
        got = np.asarray(m.get("base_color", [0, 0, 0])[:3], dtype=np.float64)
        tol = c.get("color_tol", 0.1)
        d_lin = float(np.max(np.abs(got - _srgb_to_lin(want))))
        d_srgb = float(np.max(np.abs(got - want)))
        if min(d_lin, d_srgb) > tol:
            fails.append(f"base_color={np.round(got, 3).tolist()} vs {c['base_color']} (lin diff {d_lin:.3f})")
    if "emission_color" in c:
        want = hex_rgb(c["emission_color"])
        got = np.asarray(m.get("emission", [0, 0, 0])[:3], dtype=np.float64)
        tol = c.get("color_tol", 0.1)
        if min(np.max(np.abs(got - _srgb_to_lin(want))), np.max(np.abs(got - want))) > tol:
            fails.append(f"emission={np.round(got, 3).tolist()} vs {c['emission_color']}")
    return (not fails), f"{hit[0]} [{m.get('name')}] " + ("; ".join(fails) if fails else "ok")


def _light_matches(L, c):
    why = []
    if "light_type" in c and L["type"] != c["light_type"]:
        why.append(f"type {L['type']}")
    if "position" in c:
        if "position" not in L:
            why.append("no position")
        else:
            d = float(np.linalg.norm(L["position"] - np.asarray(c["position"])))
            if d > c.get("pos_tol", 0.25):
                why.append(f"pos off {d:.2f}m")
    if "aim_at" in c and "direction" in L and "position" in L:
        ang = _angle_deg(L["direction"], np.asarray(c["aim_at"]) - L["position"])
        if ang > c.get("angle_tol_deg", 12):
            why.append(f"aim off {ang:.0f}deg")
    if "direction" in c and "direction" in L:
        ang = _angle_deg(L["direction"], c["direction"])
        if ang > c.get("angle_tol_deg", 12):
            why.append(f"dir off {ang:.0f}deg")
    if "spot_deg" in c and not _in(L.get("spot_deg"), c["spot_deg"]):
        why.append(f"spot {L.get('spot_deg')}")
    if "energy" in c and not _in(float(L["energy"]), c["energy"]):
        why.append(f"energy {L['energy']}")
    if "color" in c and L.get("color") is not None:
        want = hex_rgb(c["color"])
        got = np.asarray(L["color"][:3])
        if min(np.max(np.abs(got - _srgb_to_lin(want))), np.max(np.abs(got - want))) > c.get("color_tol", 0.1):
            why.append(f"color {np.round(got, 2).tolist()}")
    return why


def check_light(fx, c, rest):
    if not fx.lights:
        return False, "no lights"
    reasons = []
    for L in fx.lights:
        why = _light_matches(L, c)
        if not why:
            return True, f"{L['id']} ok"
        reasons.append(f"{L['id']}: " + ",".join(why))
    return False, " | ".join(reasons)[:300]


def check_light_count(fx, c, rest):
    n = sum(1 for L in fx.lights if "light_type" not in c or L["type"] == c["light_type"])
    return c.get("min", 0) <= n <= c.get("max", 10 ** 6), f"{n} lights"


def check_camera(fx, c, rest):
    fr = fx.frame(c.get("frame", rest))
    cam = fr.get("camera")
    if not cam:
        return False, "no active camera"
    why = []
    if "position" in c:
        d = float(np.linalg.norm(cam["position"] - np.asarray(c["position"])))
        if d > c.get("pos_tol", 0.25):
            why.append(f"pos {np.round(cam['position'], 2).tolist()} off {d:.2f}m")
    if "look_at" in c:
        ang = _angle_deg(cam["forward"], np.asarray(c["look_at"]) - cam["position"])
        if ang > c.get("angle_tol_deg", 6):
            why.append(f"aim off {ang:.1f}deg")
    if "lens" in c and not _in(cam.get("lens_mm"), c["lens"]):
        why.append(f"lens {cam.get('lens_mm')}")
    return (not why), ("ok" if not why else "; ".join(why))


def check_animated(fx, c, rest):
    ends = [t["frames"][1] for t in fx.tracks if t.get("n_keys", 0) >= 2]
    if not ends:
        return False, "no keyframed tracks"
    ok = max(ends) >= c.get("end_frame_min", 0) - 1e-6 and len(ends) >= c.get("min_tracks", 1)
    return ok, f"{len(ends)} tracks, last key {max(ends)}"


def check_rig(fx, c, rest):
    n = max([len(r.get("bones", [])) for r in fx.rigs] or [0])
    return n >= c.get("min_bones", 1), f"max bones {n}"


def check_bone_tip(fx, c, rest):
    fr = fx.frame(c["frame"])
    if not fr["bones"]:
        return False, "no bones"
    p = np.asarray(c["position"])
    d = min(float(np.linalg.norm(t - p)) for _, t in fr["bones"].values())
    return d <= c.get("tol", 0.05), f"closest bone tail {d:.3f}m from target"


def check_object_near(fx, c, rest):
    hit = _object_at(fx.frame(rest), c["rest_point"])
    if hit is None:
        return False, f"no object at {c['rest_point']} in rest frame"
    name = hit[0]
    fr = fx.frame(c["frame"])
    cands = [m for m in fr["meshes"] if m[0] == name]
    if not cands:
        return False, f"{name} missing at frame {c['frame']}"
    V = cands[0][1]
    ctr = (V.min(axis=0) + V.max(axis=0)) / 2
    d = float(np.linalg.norm(ctr - np.asarray(c["position"])))
    return d <= c.get("tol", 0.08), f"{name} center {np.round(ctr, 3).tolist()} ({d:.3f}m off)"


def check_object_touches(fx, c, rest):
    hit = _object_at(fx.frame(rest), c["rest_point"])
    if hit is None:
        return False, f"no object at {c['rest_point']} in rest frame"
    name = hit[0]
    cands = [m for m in fx.frame(c["frame"])["meshes"] if m[0] == name]
    if not cands:
        return False, f"{name} missing at frame {c['frame']}"
    V = cands[0][1]
    p = np.asarray(c["position"])
    lo, hi = V.min(axis=0), V.max(axis=0)
    d = float(np.linalg.norm(np.maximum(0, np.maximum(lo - p, p - hi))))
    return d <= c.get("tol", 0.05), f"{name} AABB is {d:.3f}m from {c['position']} at frame {c['frame']}"


CHECKS = {
    "object_touches": check_object_touches,
    "material": check_material,
    "light": check_light,
    "light_count": check_light_count,
    "camera": check_camera,
    "animated": check_animated,
    "rig": check_rig,
    "bone_tip": check_bone_tip,
    "object_near": check_object_near,
}


def run_checks(fx, checks, rest):
    out = []
    for c in checks:
        fn = CHECKS[c["type"]]
        try:
            ok, detail = fn(fx, c, rest)
        except Exception as e:  # noqa: BLE001 - a malformed candidate scene must not crash scoring
            ok, detail = False, f"check error: {e}"
        out.append({"type": c["type"], "name": c.get("name", c["type"]), "pass": bool(ok), "detail": detail})
    return out
