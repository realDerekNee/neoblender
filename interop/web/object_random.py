"""Blender's own Object Info > Random for every object, so parts told apart by it keep their shades.

Each of Classroom's desks takes its wood tone from it. The bake proxy joins them all into one object, so the number has
to be carried along, and a made-up one gives the light wood to another chair. For an instance Blender's API has the
number; for a plain object it says 0, and the number is a hash of the object's name (Blender's BLI_hash_string and
BLI_hash_int_2d, which Cycles and EEVEE share).
"""
import numpy as np
from mathutils.kdtree import KDTree

M = 0xFFFFFFFF


def _hash_string(s):
    h = 0
    for c in s.encode():
        h = (h * 37 + c) & M
    return h


def _hash_int_2d(x, y):
    """Bob Jenkins' lookup3, as in BLI_hash.h."""
    v = [(0xDEADBEEF + (2 << 2) + 13) & M] * 3
    v[0], v[1] = (v[0] + x) & M, (v[1] + y) & M
    for i, j, k in ((2, 1, 14), (0, 2, 11), (1, 0, 25), (2, 1, 16), (0, 2, 4), (1, 0, 14), (2, 1, 24)):
        v[i] = ((v[i] ^ v[j]) - (((v[j] << k) | (v[j] >> (32 - k))) & M)) & M
    return v[2]


def by_name(name):
    return _hash_int_2d(_hash_string(name), 0) / M


def _kin(o):
    """What an object shares with a copy of it: its data, and its name without the number."""
    data = o.original.data
    name, _, number = o.name.rpartition(".")
    return data and data.session_uid, name if name and number.isdigit() else o.name


def of_instances(depsgraph):
    """(what a copy shares with it, world matrix, random) of every instance. Read before instances are made real."""
    return [(_kin(i.object), np.array(i.matrix_world), (i.random_id & M) / M)
            for i in depsgraph.object_instances if i.is_instance]


def made_real(objects, instances):
    """{object's session_uid: random} for the objects that `instances` became: the one in the same place, and of
    several there the one with the same data, or else (nodes make new data) with the same name."""
    tree = KDTree(len(instances))
    for k, (_, m, _) in enumerate(instances):
        tree.insert(m[:3, 3], k)
    tree.balance()
    out = {}
    for o in objects:
        here, (data, name) = np.array(o.matrix_world), _kin(o)
        eps = 1e-4 * max(1.0, np.abs(here).max())
        near = [k for _, k, _ in tree.find_range(here[:3, 3], eps) if np.abs(instances[k][1] - here).max() < eps]
        if near:
            best = min(near, key=lambda k: (instances[k][0][0] != data, instances[k][0][1] != name))
            out[o.session_uid] = instances[best][2]
    return out
