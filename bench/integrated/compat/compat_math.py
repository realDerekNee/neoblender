"""Numeric conventions shared by the instance and pass adapters. No scene keys."""
MASK = (1 << 32) - 1


def particle_index(instance):
    # Parent index, not the object random ID. Children without a valid parent
    # use Cycles' zero attribute. Match the material-nodes snapshot adapter.
    system = instance.particle_system
    if system is None:
        return 0
    k = int(instance.persistent_id[0])
    return k if 0 <= k < len(system.particles) and k < (1 << 24) else 0


def particle_random(index):
    """Cycles hash_uint2(index, 0), matching material_nodes.metal's 32-bit arithmetic."""
    base = 0xDEADBEEF + (2 << 2) + 13
    words = [(base + index) & MASK, base, base]
    for dest, shift in zip((2, 0, 1, 2, 0, 1, 2), (14, 11, 25, 16, 4, 14, 24)):
        src = words[dest - 1]
        words[dest] = ((words[dest] ^ src) - ((src << shift) | (src >> (32 - shift)))) & MASK
    return words[2] / MASK


def pair_coefficients(op, zero, one, absorption, scattering):
    """Collapse independent absorption + scatter into one RGB Principled medium.

    Metal evaluates s=D*C and a=D*(1-C)*(1-sqrt(A)). Solve for C,A
    per hit so texture modulation survives. Division by zero maps to zero.
    """
    ca, da = absorption
    cs, ds = scattering
    da, ds = op(15, da, zero), op(15, ds, zero)
    density = op(0, da, ds)
    a = op(2, op(15, zero, op(1, one, ca)), da)
    s = op(2, cs, ds)
    color = op(3, s, density)
    root = op(15, zero, op(1, one, op(3, a, op(1, density, s))))
    return color, density, op(2, root, root)


def choose(project, original):
    """Preserve the compositor and its native passes when both features are present."""
    if project["compositor"] and project["world_input"] and not project["light_inputs"]:
        return "instanced"
    return original(project)
