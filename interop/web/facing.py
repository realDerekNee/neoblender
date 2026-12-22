"""Which faces a visitor sees from behind, as plain array work (tests: python3 test_facing.py).

Cycles' camera shades both sides of a face, so a model whose faces point inwards looks right in Blender. A bake
only lights the front: Cozy Kitchen's milk and the caps of Classroom's window posts, modelled inside out, baked
black. The converter turns such faces round before it bakes (blend_to_web.py).
"""
import math

import numpy as np


def patches(corner_edge, corner_vert, edge_first, corner_face, faces):
    """A label per face; faces share one when edges between them (used by just the two, wound the same way) join them."""
    ce, forward = np.asarray(corner_edge), np.asarray(corner_vert) == np.asarray(edge_first)[corner_edge]
    cf = np.asarray(corner_face)
    order = np.argsort(ce, kind="stable")
    e, f, d = ce[order], cf[order], forward[order]
    start = np.flatnonzero(np.r_[True, e[1:] != e[:-1]]) if len(e) else np.zeros(0, int)
    two = start[np.diff(np.r_[start, len(e)]) == 2]
    two = two[d[two] != d[two + 1]]
    a, b = f[two], f[two + 1]
    label = np.arange(faces)
    while True:
        la, lb = label[a], label[b]
        if (la == lb).all():
            return label
        low = np.minimum(la, lb)
        np.minimum.at(label, la, low)
        np.minimum.at(label, lb, low)
        while (label[label] != label).any():
            label = label[label]


def viewpoints(cam, forward, center, limit=0.0):
    """Where a visitor looks from: the film's camera and stops of the viewer's orbit (z up; `limit` degrees each way,
    never under the film's camera; 0: all the way round)."""
    cam, forward, center = (np.asarray(v, float) for v in (cam, forward, center))
    forward = forward / np.linalg.norm(forward)
    target = cam + forward * max(0.02, float((center - cam) @ forward))
    off = cam - target
    r, az = float(np.linalg.norm(off)), math.atan2(off[1], off[0])
    el = math.asin(max(-1.0, min(1.0, off[2] / r)))
    turn, rise = math.radians(limit or 180), math.radians(limit or 35)
    out = []
    for up in (0.0, rise):
        for k in ((-1, 0, 1) if limit else range(-3, 5)):
            if up or k:
                a, b = az + (k * turn if limit else k * turn / 4), min(math.radians(85), el + up)
                out.append(target + r * np.array([math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), math.sin(b)]))
    return cam, out


def drawn_part(p, v, target, near):
    """How far from p towards an eye at v that looks at `target` things can hide p: up to the eye's clip plane, `near`
    ahead of it. What is nearer isn't drawn (the wall an interior is filmed through). 0 or less: p itself is nearer."""
    p, v, target = (np.asarray(x, float) for x in (p, v, target))
    ahead, way = target - v, p - v
    far = float(np.linalg.norm(way))
    depth = float(way @ ahead) / max(float(np.linalg.norm(ahead)), 1e-12)
    return far * (1 - near / depth) if depth > 0 else 0.0


def behind(points, normals, owner, cam, ring, clear):
    """The owners mostly seen from behind: three samples in view show their back for each one that shows its front.

    `points`, `normals`: samples on each owner's faces; `clear(p, v)`: nothing opaque between the two. The film's
    camera decides for what it sees, the rest of the orbit for what only that sees; a sheet seen from both sides
    stays as it is."""
    owner, out = np.asarray(owner), set()
    order = np.argsort(owner, kind="stable")
    cuts = np.flatnonzero(np.r_[True, np.diff(owner[order]) != 0]) if len(owner) else []
    for i0, i1 in zip(cuts, [*cuts[1:], len(owner)]):
        ids = order[i0:i1]
        p, n = points[ids], normals[ids]
        for views in ([cam], ring):
            front = back = 0
            for v in views:
                to = np.asarray(v, float) - p
                side = (to * n).sum(axis=1) / np.maximum(np.linalg.norm(to, axis=1), 1e-12)
                for k in np.flatnonzero(np.abs(side) > 0.1):
                    if clear(p[k], v):
                        front, back = front + (side[k] > 0), back + (side[k] < 0)
            if front or back:
                if back >= 3 * max(front, 1) or back and not front:
                    out.add(int(owner[ids[0]]))
                break
    return out
