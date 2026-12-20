"""The integrated Studio match must not use the saved, clamped beauty preset."""


def check(t):
    if (t["controls"] != [0, 0, 0] or t["depth"] != [12, 12, 4, 12]
            or t["device"] != "GPU" or not t["metal"] or t["dither"] != 0
            or t["caustics"] != [True, True]):
        raise ValueError(f"incompatible product transport {t}")
    return t


def configure(scene, prefs):
    scene.frame_set(scene.frame_start)
    c = scene.cycles
    c.sample_clamp_direct = c.sample_clamp_indirect = c.blur_glossy = 0
    c.glossy_bounces = c.max_bounces
    scene.render.dither_intensity = 0
    return receipt(scene, prefs)


def receipt(scene, prefs):
    c = scene.cycles
    devices = [d for d in prefs.devices if d.use]
    if any(d.type != "METAL" for d in devices):
        raise ValueError("mixed or CPU devices")
    return check(dict(controls=[c.sample_clamp_direct, c.sample_clamp_indirect, c.blur_glossy],
                      depth=[c.max_bounces, c.glossy_bounces, c.diffuse_bounces, c.transmission_bounces],
                      device=c.device, metal=[d.name for d in devices], seed=c.seed,
                      caustics=[c.caustics_reflective, c.caustics_refractive], frame=scene.frame_current,
                      view=scene.view_settings.view_transform, dither=scene.render.dither_intensity))
