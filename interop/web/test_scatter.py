"""scatter.py: python3 interop/web/test_scatter.py (needs numpy)."""
import numpy as np

from scatter import scattered_albedo

warm = np.array([1.2, 0.97, 0.7], dtype=np.float32)
warm /= 0.2126 * warm[0] + 0.7152 * warm[1] + 0.0722 * warm[2]
irr = np.broadcast_to(0.5 * warm, (4, 4, 3)).copy()
colour = np.array([0.2, 0.7, 0.9], dtype=np.float32)
share = np.zeros((4, 4), dtype=np.float32)
share[0], share[1], share[2, :2] = 1.0, 0.44, 0.01  # skin, ice, nearly clear
full = colour * irr * share[..., None]  # what Cycles' diffuse pass holds

albedo, light, mask, tint = scattered_albedo(full, irr, share)
assert np.allclose(tint, warm, atol=1e-4)
assert mask[:2].all() and not mask[2:].any()
assert np.allclose(albedo[0], colour, atol=1e-3)
assert np.allclose(albedo[1], colour, atol=1e-3), "ice keeps its colour: the viewer takes the share off once"
assert np.allclose(light[:2], irr[:2], atol=1e-3)

# A page where everything scatters has nothing to read the light's colour from: the light stays grey.
_, light, mask, tint = scattered_albedo(full[:2], irr[:2], share[:2])
assert mask.all() and np.allclose(tint, 1) and np.allclose(light[..., 0], light[..., 2])
# Never above white; what is above goes to the light, so albedo x light is still what Cycles shows: ice in blue light,
# and the unlit side of an ear with the sun behind it.
blue = full * np.array([1, 1, 3], dtype=np.float32)
albedo, light, mask, _ = scattered_albedo(blue, irr, share)
assert albedo.max() <= 1 and albedo[1, 0, 2] == 1
assert np.allclose((albedo * light * share[..., None])[mask], blue[mask], atol=1e-4)
assert np.allclose(light[2:], irr[2:], atol=1e-3), "only where something scatters"
dark = irr.copy()
dark[0] = 0
albedo, light, mask, _ = scattered_albedo(full, dark, share)
assert np.allclose((albedo * light)[0], full[0], atol=1e-4)
print("scatter ok")
