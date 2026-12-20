"""Deterministic generators. Recipes are ordinary JSON, independent of Blender."""
import copy
import math
import random

from fixtures import block, mat, plane, scene

UNITS = {"meters": 1., "millimeters": .001, "centimeters": .01, "inches": .0254, "feet": .3048}
NODES = ("diffuse", "principled", "metal", "glass", "transmission", "mix", "coat", "sss")
LIGHTS = ("point", "area", "sun", "tiny", "sphere")
FAMILIES = ("macro", "emit_mix", "wide_sun", "near_point", "stripe", "polar", "sun_mirror", "point_mirror", "pin")


def hdr(pattern):
    # Small uncompressed Radiance fixtures. Both engines decode the same bytes.
    w, h = {"primary": (16, 8), "stripe": (16, 8), "polar": (8, 2), "loft": (32, 16)}[pattern]
    data = bytearray(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n", "ascii")
    for y in range(h):
        for x in range(w):
            if pattern == "primary":
                rgb = [128,0,1,129]
            elif pattern == "stripe":
                rgb = [128, 128, 128, 130] if x % 2 else [0]*4
            elif pattern == "polar":
                rgb = [128, 128, 128, 129] if not y else [0]*4
            elif (x in range(3, 7) or x == 22) and 2 <= y <= 6:
                rgb = [205, 140, 92, 132]
            else:
                rgb = [60+y*3, 92+y, 148-y, 127]
            data.extend(rgb)
    return bytes(data)


def color(rng, low=.08):
    return [rng.uniform(low, .95) for _ in range(3)]


def material(rng, kind):
    rgb, r = color(rng), rng.choice([0., .05, .24, .46, .78, .94])
    m = mat(rgb, roughness=r, ior=rng.uniform(1.16, 2.1))
    extra = dict(node=kind)
    if kind in ("diffuse", "mix"):
        m = mat(rgb)
        if kind == "mix":
            rgb2, t = color(rng), rng.uniform(.05, .95)
            extra.update(colors=[rgb, rgb2], weight=t)
            m["base_color"] = [a*(1-t)+b*t for a, b in zip(rgb, rgb2)]
    elif kind == "metal":
        m.update(metallic=1.)
    elif kind == "coat":
        m.update(clearcoat=rng.random(), clearcoat_roughness=rng.uniform(.04, .6))
    elif kind == "glass":
        # Cycles Glass tints reflection and transmission, Principled does not.
        m.update(transmission=1., base_color=[1.]*3)
    elif kind == "transmission":
        m.update(transmission=rng.uniform(.2, 1.))
    elif kind == "sss":
        extra.update(sss=rng.uniform(.3, 1.), scale=rng.uniform(.03, .35))
    if kind != "sss" and rng.random() < .15:
        m.update(alpha=rng.uniform(.15, .9))
    return dict(material=m, **extra)


def light(rng, kind, index=0):
    pos = [rng.uniform(-1.9, 1.9), rng.uniform(-1.9, .9), rng.uniform(1.9, 3.5)]
    if kind == "sun":
        k = dict(type="sun", direction=[rng.uniform(-.7, .7), .4, -1.],
                 angle_deg=rng.choice([0., .53, 8., 25., 60., 100.]))
        p = rng.uniform(.7, 4)
    elif kind in ("area", "tiny"):
        size = [rng.uniform(.16, 2.) for _ in range(2)] if kind == 'area' else [rng.choice([.004, .02, .05])]*2
        k = dict(type="area", position=pos, target=[0., 0., .25], size=size)
        p = rng.uniform(8, 55)
    else:
        k = dict(type="point", position=pos, radius=rng.uniform(.22, .84) if kind == "sphere" else 0.)
        p = rng.uniform(35, 180)
    return dict(id=f"L{index}", kind=k, energy=p, color=color(rng, .45))


def convert(v, units):
    unit = UNITS[units]
    v.update(units=units, metres=unit)
    vector = lambda p: [x/unit for x in p]
    for ob in v["objects"].values():
        ob["vertices"] = [vector(p) for p in ob["vertices"]]
    cam = v["camera"]
    for key in ("position", "target"):
        cam[key] = vector(cam[key])
    if "dof_focus_dist" in cam:
        cam["dof_focus_dist"] /= unit
    for lamp in v["lights"]:
        q = lamp["kind"]
        if q["type"] != "sun":
            lamp["energy"] /= unit**2
            for key in ("position", "target", "size"):
                if key in q:
                    q[key] = vector(q[key])
            if "radius" in q:
                q["radius"] /= unit
    if "fog_density" in v["world"]:
        v["world"]["fog_density"] *= unit
    if "travel" in v:
        v["travel"] /= unit
    return v


def stress(rng, family, minimal=False):
    # Stratify rare configurations that otherwise take millions of draws.
    v = scene(dict(p=plane(0, mat(.8))), [], lens=50, eye=[0, 0, 2.])
    if family == "macro":
        d = rng.uniform(.014, .038)
        v["camera"].update(position=[0, 0, d], lens_mm=18., dof_fstop=rng.uniform(.8, 1.6), dof_focus_dist=d)
        v["objects"]["p"] = plane(0, mat(0), -1, 0, -1, 1)
        v["world"]["bg_color"] = [1.]*3
    elif family == "emit_mix":
        size = rng.uniform(.2, .7)
        m = mat(0, emission=[1.]*3, emission_strength=8., alpha=rng.uniform(.09, .55))
        v["objects"]["lamp"] = dict(plane(1., m, .62, .62+size, -size, size), node="emitter")
    elif family in ("wide_sun", "sun_mirror"):
        k = dict(type="sun", direction=[0, 0, -1], angle_deg=rng.uniform(60., 135.) if family == "wide_sun" else 20.)
        v["lights"] = [dict(id="sun", kind=k, energy=2., color=[1.]*3)]
    elif family in ("near_point", "point_mirror"):
        k = dict(type="point", position=[0., 0., 1.], radius=rng.uniform(.5, .92) if family == "near_point" else .22)
        v["lights"] = [dict(id="point", kind=k, energy=12., color=[1.]*3)]
    elif family == "pin":
        edge = rng.uniform(.0012, .005)
        k = dict(type="area", position=[0,0,4.], target=[0,0,0], size=[edge]*2)
        v["lights"] = [dict(id="pin", kind=k, energy=16*math.pi, color=[1.]*3)]
    elif family == "stripe":
        v["camera"].update(target=[1., 0., 2.], up=[0, 0, 1], lens_mm=26.)
        v["world"].update(pattern=family, hdri_rotation_deg=11.25+22.5*rng.randrange(16))
    elif family == "polar":
        v["world"].update(pattern=family, hdri_rotation_deg=0.)
    else:
        raise ValueError(family)
    if family.endswith("_mirror"):
        v["world"]["bg_color"] = [.002]*3
        v["objects"]["p"].update(node="metal", material=mat(1, ior=1.5, metallic=1., roughness=0.))
    if not minimal:
        v["objects"]["prop"] = block(-.53, .33, .01, -.32, .64, .31, mat(.5))
        v["lights"].append(light(rng, "area", 1))
        v["lights"][-1]["energy"] *= .012
    return v


def generate(index, seed=61743, family=None, minimal=False):
    rng = random.Random(f"fuzz1:{seed}:{index}")
    if family is None:
        family = FAMILIES[index//5 % len(FAMILIES)] if index % 5 == 0 else "studio"
    if family != "studio":
        v = stress(rng, family, minimal)
    else:
        obs = dict(floor=plane(0., mat(color(rng)), -4, 4, -4, 4))
        shape = rng.choice(("box", "slab", "diamond"))
        z = rng.uniform(.12, .45) if shape == "slab" else rng.uniform(.72, 1.35)
        main = block(-.58, -.47, .005, .58, .47, z, mat())
        if shape == "diamond":
            main = dict(vertices=[[0,0,z], [0,0,.005], [.72,0,z/2], [0,.72,z/2], [-.72,0,z/2], [0,-.72,z/2]],
                        faces=[face for i in range(4) for face in ([0,i+2,(i+1)%4+2],[1,(i+1)%4+2,i+2])])
        angle = rng.uniform(-.8, .8)
        c, s = math.cos(angle), math.sin(angle)
        main["vertices"] = [[x*c-y*s, x*s+y*c, h] for x,y,h in main["vertices"]]
        obs["hero"] = dict(main, **material(rng, rng.choice(NODES)))
        if rng.random() < .6:
            obs["side"] = dict(block(.86, -.2, .01, 1.18, .21, rng.uniform(.3, 1.5), mat()),
                               **material(rng, rng.choice(NODES[:-1])))
        lamps = [light(rng, rng.choice(LIGHTS), i) for i in range(rng.choice([1, 1, 2, 3]))]
        v = scene(obs, lamps, env=rng.uniform(.025, .48), lens=rng.uniform(38, 70),
                  eye=[rng.uniform(-1., 1.), -3.4, rng.uniform(1.1, 2.7)], aim=[.05,0,.48], up=[0,0,1])
        v["shape"] = shape
        if rng.random() < .24:
            v["world"].update(pattern="loft", hdri_rotation_deg=rng.uniform(-180., 180.), strength=rng.uniform(.1, .65))
        if rng.random() < .12:
            v["world"].update(fog_density=rng.uniform(.02, .25), fog_color=color(rng, .32),
                              fog_anisotropy=rng.uniform(-.6, .6))
        if rng.random() < .25:
            v["camera"].update(dof_fstop=rng.uniform(.8, 4.), dof_focus_dist=rng.uniform(.7, 4.))
        if rng.random() < .08:
            v["travel"] = rng.uniform(.15, .65)
    v.update(family=family, index=index, campaign=seed)
    v = convert(v, "meters" if minimal else rng.choice(list(UNITS)))
    v.pop("seed")
    return v


def frames(v, seed, out):
    """Box shutter with four equal-weight time strata on both engines."""
    count = 4 if v.get("travel") else 1
    if v["spp"] % count:
        raise ValueError("use a multiple of four spp for motion")
    for i in range(count):
        c = copy.deepcopy(v)
        if count > 1:
            dx = c["travel"]*((i+.5)/count-.5)
            for key in ("position", "target"):
                c["camera"][key][0] += dx
        if "pattern" in c["world"]:
            pattern = c["world"]["pattern"]
            c["world"]["hdri_path"] = str(out / (pattern+".hdr"))
        yield dict(c, seed=seed+10007*i, spp=c["spp"]//count)


def volume_case(recipe, *, finite=False):
    """Opt a dark infinite medium into one bounce, preserving the original sun rig.

    Only add a local emitter in an explicitly labelled follow-up. Its power and
    extent are defined in metres and converted just like the ordinary lights.
    """
    if not recipe["world"].get("fog_density", 0) or any(
            l["kind"]["type"] != "sun" for l in recipe["lights"]):
        raise ValueError("expected a sun-only homogeneous world volume")
    v = copy.deepcopy(recipe)
    v["volume_bounces"] = 1
    if finite:
        unit = v["metres"]
        lamp = dict(id="local_fog_probe", energy=36./(unit*unit), color=[1., 1., 1.],
                    kind=dict(type="area", position=[1./unit, -1./unit, 2.5/unit],
                              target=[0., 0., 0.], size=[1.5/unit, 1.5/unit]))
        v["lights"].append(lamp)
    return v
