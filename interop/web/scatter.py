"""The colour a subsurface material shows, as an albedo a renderer without subsurface can use.

The raster multiplies albedo by irradiance and the path tracer has no subsurface, so both would show the plain base
colour where Cycles shows the scattered one. Cycles' own diffuse result over the light that fell there is that colour.
"""
import numpy as np

MIN_SHARE = 0.05  # with less diffuse than this (nearly clear glass, metal) there is no scattered colour to read


def scattered_albedo(full, irr, share):
    """The albedo and the light of a page's subsurface texels.

    full: Cycles' coloured diffuse result; irr: the irradiance; share: how much of the surface is diffuse, 0 where
    the material scatters nothing. A material that also transmits (ice) or is part metal has only that share of its
    diffuse in `full`, and the viewer takes the same share off the albedo again: without dividing by it, Under the
    Ice's berg (transmission 0.56) came out at 0.44 of its brightness.

    Returns albedo, light, the texels they are for, and the light's tint.
    """
    mask = share > MIN_SHARE
    grey = (0.2126 * irr[..., 0] + 0.7152 * irr[..., 1] + 0.0722 * irr[..., 2])[..., None]
    # The light's colour, from the texels that scatter nothing: the lightmap keeps it and the albedo loses it, so
    # Render (whose lights have that colour) doesn't tint the scattered colour a second time.
    plain = (share <= 0) & (grey[..., 0] > 1e-3)
    tint = np.ones(3, dtype=np.float32)
    if plain.any():
        tint = (irr[plain] / grey[plain]).mean(axis=0)
        tint = tint / max(1e-4, float(0.2126 * tint[0] + 0.7152 * tint[1] + 0.0722 * tint[2]))
    light = grey * tint
    shown = full / np.maximum(share, MIN_SHARE)[..., None]
    albedo = np.clip(shown / np.maximum(light, 1e-4), 0, 1)
    # Light bluer than the scene's, or scattered in from the lit side, can show more than white would: an albedo stops
    # at 1, so the lightmap carries the rest.
    return albedo, np.where(mask[..., None], np.maximum(light, shown), light), mask, tint
