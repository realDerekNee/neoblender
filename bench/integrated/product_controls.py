"""Preserve the Cycles transport stored in each source file. Recheck after every draw."""
from scene_profile import CONTROLS, LIMITS, settings


def check(t, saved=None):
    controls, depth = settings(saved if saved is not None else t['source'])
    if (t["controls"] != controls or t["depth"] != depth or settings(t['source']) != (controls, depth)
            or t["device"] != "GPU" or not t["metal"] or t["dither"] != 0
            or t["caustics"] != [True, True] or t.get("minimum") != [0, 0]):
        raise ValueError(f"incompatible product transport {t}")
    return t


def configure(scene, prefs):
    scene.frame_set(scene.frame_start)
    scene.render.dither_intensity = 0
    return receipt(scene, prefs)


def receipt(scene, prefs):
    c = scene.cycles
    devices = [d for d in prefs.devices if d.use]
    if any(d.type != "METAL" for d in devices):
        raise ValueError("mixed or CPU devices")
    source = {k: getattr(c, k) for k in CONTROLS + LIMITS}
    controls, depth = settings(source)
    return check(dict(controls=controls, depth=depth, source=source,
                      device=c.device, metal=[d.name for d in devices], seed=c.seed,
                      minimum=[c.min_light_bounces, c.min_transparent_bounces],
                      caustics=[c.caustics_reflective, c.caustics_refractive], frame=scene.frame_current,
                      view=scene.view_settings.view_transform, dither=scene.render.dither_intensity))
