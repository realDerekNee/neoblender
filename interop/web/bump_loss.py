"""How much light a material's bump and normal maps cost it (tests: blender -b --factory-startup --python test_bump_loss.py).

Bumps steeper than the light falls on them give back less of it: Lynxsdesign's sofas are a 0.8 white, and with a bump a
metre high in their weave they return as much as a 0.25 grey. The lightmap has that loss, so the live view shows it. The
path tracer reads the page's normal map, where a weave finer than a texel has averaged out, and lit the sofas white. So
the loss goes from the light into the colour: their product stays what it was, and the path tracer finds a grey.
"""
import numpy as np

from flat_styles import trees

LEAST, WORTH = 0.15, 0.9


def losses(bumped, plain, ids, texels=64):
    """{material number: light with its bumps / light without} for those that lose at least a tenth. `bumped` and
    `plain` (h, w, 3): the same light bake with and without bumps; `ids` (h, w): material numbers, 0 for none."""
    lum = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    a, b, i = bumped.reshape(-1, 3) @ lum, plain.reshape(-1, 3) @ lum, ids.reshape(-1).astype(np.int64)
    n = int(i.max(initial=0)) + 1
    count = np.bincount(i, minlength=n)
    a, b = np.bincount(i, a, n), np.bincount(i, b, n)
    return {k: float(max(LEAST, a[k] / b[k])) for k in range(1, n)
            if count[k] >= texels and b[k] / count[k] > 1e-4 and a[k] / b[k] < WORTH}


BUMPS = ("ShaderNodeBump", "ShaderNodeNormalMap", "ShaderNodeBevel")


def bumpy(mat):
    return any(l.from_node.bl_idname in BUMPS for nt in trees(mat) for l in nt.links)


class Unbumped:
    """The materials without their bumps, until restore()."""

    def __init__(self, mats):
        self.cut = []
        for nt in dict.fromkeys(t for m in mats for t in trees(m)):
            for l in list(nt.links):
                if l.from_node.bl_idname in BUMPS:
                    self.cut.append((nt, l.from_socket, l.to_socket))
                    nt.links.remove(l)

    def restore(self):
        for nt, a, b in self.cut:
            nt.links.new(a, b)
        self.cut = []
