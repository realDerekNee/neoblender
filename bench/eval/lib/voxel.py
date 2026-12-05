"""Solid voxelization + IoU for scoring (numpy + scipy.ndimage).

Method (robust to open meshes, overlapping parts and non-manifold input):
  1. Ground planes are dropped (see `is_ground`).
  2. Every triangle is sampled on a barycentric lattice with spacing <= pitch/2 and the hit voxels are
     marked (surface shell, 26-connected).
  3. `binary_fill_holes` (6-connected background) fills every region the outside cannot reach, so
     closed parts become solid; open surfaces stay a one-voxel shell instead of leaking. A second fill of
     the shell dilated by CLOSE_ITERS voxels (then eroded back) is OR-ed in, so hairline cracks from CSG
     seams do not turn a visually closed part into a hollow shell; real holes (missing faces) still leak.
  4. Candidate and reference are voxelized on the same lattice: pitch = (longest side of the reference's
     non-ground AABB) / (RES + 0.37), origin on a half-voxel offset lattice (both choices keep faces at
     round task coordinates off voxel boundaries, where float32 rounding would flip a whole layer),
     grid = union AABB + 2 voxels.
IoU = |A and B| / |A or B|. Volumes are voxel counts * pitch^3.
"""

import numpy as np
from scipy import ndimage

RES = 128                # voxels along the reference's longest side
MAX_VOXELS = 24_000_000  # safety cap for wildly wrong candidates (pitch grows instead)
CLOSE_ITERS = 1          # morphological closing radius (voxels) before the solid fill
GROUND_MAX_THICK = 0.03  # m
GROUND_MAX_TOP = 0.03    # |top z| <= this
GROUND_MIN_AREA = 2.0    # m^2 footprint


def open_edges(V, F, tol=1e-5):
    """Boundary (used once) and non-manifold (used > 2 times) edge counts after welding vertices by position."""
    if len(F) == 0:
        return 0, 0
    key = np.round(np.asarray(V, dtype=np.float64) / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    Fw = inv.reshape(-1)[F]
    Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 2] != Fw[:, 0])]
    E = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1)
    _, c = np.unique(E, axis=0, return_counts=True)
    return int((c == 1).sum()), int((c > 2).sum())


def is_ground(V):
    lo, hi = V.min(axis=0), V.max(axis=0)
    ext = hi - lo
    return ext[2] <= GROUND_MAX_THICK and abs(hi[2]) <= GROUND_MAX_TOP and ext[0] * ext[1] >= GROUND_MIN_AREA


def split_ground(meshes):
    keep, ground = [], []
    for m in meshes:
        V = m[1]
        if len(V) == 0:
            continue
        (ground if is_ground(V) else keep).append(m)
    return keep, ground


def aabb(meshes):
    if not meshes:
        return None
    lo = np.min([m[1].min(axis=0) for m in meshes], axis=0)
    hi = np.max([m[1].max(axis=0) for m in meshes], axis=0)
    return lo, hi


_BARY = {}


def _bary(n):
    if n not in _BARY:
        ij = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
        a = np.array(ij, dtype=np.float64) / n
        _BARY[n] = np.c_[1.0 - a.sum(axis=1), a]
    return _BARY[n]


def surface_points(V, F, spacing):
    T = V[F]  # (m,3,3)
    e = np.maximum.reduce([np.linalg.norm(T[:, 1] - T[:, 0], axis=1),
                           np.linalg.norm(T[:, 2] - T[:, 1], axis=1),
                           np.linalg.norm(T[:, 0] - T[:, 2], axis=1)])
    n = np.clip(np.ceil(e / spacing).astype(np.int64), 1, 4000)
    pts = [T.reshape(-1, 3)]
    for k in np.unique(n):
        if k <= 1:
            continue
        sel = T[n == k]
        B = _bary(int(k))
        # chunk to bound memory
        step = max(1, 4_000_000 // (len(B) * 3))
        for s in range(0, len(sel), step):
            pts.append(np.einsum("pk,tkd->tpd", B, sel[s:s + step]).reshape(-1, 3))
    return np.concatenate(pts)


class Grid:
    def __init__(self, lo, hi, pitch):
        self.pitch = pitch
        # half-voxel offset: faces at "round" task coordinates land mid-voxel instead of on a boundary
        self.origin = (np.floor(lo / pitch) - 2.5) * pitch
        top = np.ceil(hi / pitch) * pitch + 2 * pitch
        self.shape = tuple(int(x) for x in np.maximum(np.round((top - self.origin) / pitch), 1))

    def occupancy(self, meshes):
        occ = np.zeros(self.shape, dtype=bool)
        for m in meshes:
            V, F = m[1], m[2]
            if len(F) == 0:
                continue
            P = surface_points(V, F, self.pitch * 0.5)
            idx = np.floor((P - self.origin) / self.pitch).astype(np.int64)
            ok = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)
            idx = idx[ok]
            occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        solid = ndimage.binary_fill_holes(occ)
        if CLOSE_ITERS:
            # Seal hairline cracks (CSG seams, T-junction gaps up to ~2 voxels) that would otherwise let the
            # flood fill leak and report an almost-closed solid as a hollow shell. Dilate the surface shell,
            # fill, erode back, and union with the plain fill so nothing real is removed.
            d = ndimage.binary_dilation(occ, iterations=CLOSE_ITERS)
            solid |= ndimage.binary_erosion(ndimage.binary_fill_holes(d), iterations=CLOSE_ITERS, border_value=0)
        return solid

    def at(self, occ, p):
        i = np.floor((np.asarray(p, dtype=np.float64) - self.origin) / self.pitch).astype(np.int64)
        if np.any(i < 0) or np.any(i >= np.array(self.shape)):
            return False
        return bool(occ[i[0], i[1], i[2]])


def make_grid(ref_meshes, cand_meshes, res=None):
    rb = aabb(ref_meshes)
    cb = aabb(cand_meshes)
    if rb is None:
        raise ValueError("reference has no non-ground geometry")
    # non-round divisor so faces at round coordinates rarely coincide with voxel boundaries
    pitch = float(np.max(rb[1] - rb[0])) / ((res or RES) + 0.37)
    lo, hi = rb
    if cb is not None:
        lo, hi = np.minimum(lo, cb[0]), np.maximum(hi, cb[1])
    n = np.prod((hi - lo) / pitch + 5)
    if n > MAX_VOXELS:
        pitch *= (n / MAX_VOXELS) ** (1 / 3)
    return Grid(lo, hi, pitch)


def compare(ref_meshes, cand_meshes, probes=None, res=None):
    """IoU + volume/bbox errors between two lists of (name, V, F) (ground planes already removed)."""
    g = make_grid(ref_meshes, cand_meshes, res)
    A = g.occupancy(ref_meshes)
    B = g.occupancy(cand_meshes) if cand_meshes else np.zeros(g.shape, dtype=bool)
    inter = np.logical_and(A, B).sum()
    union = np.logical_or(A, B).sum()
    v = g.pitch ** 3
    rb = aabb(ref_meshes)
    cb = aabb(cand_meshes)
    ext = float(np.max(rb[1] - rb[0]))
    if cb is not None:
        bb_abs = float(max(np.max(np.abs(cb[0] - rb[0])), np.max(np.abs(cb[1] - rb[1]))))
    else:
        bb_abs = float("inf")
    out = {
        "iou": float(inter / union) if union else 0.0,
        "vol_ref": float(A.sum() * v),
        "vol_cand": float(B.sum() * v),
        "bbox_err": bb_abs,
        "bbox_err_rel": bb_abs / ext if ext > 0 else None,
        "pitch": g.pitch,
        "grid": list(g.shape),
    }
    out["vol_rel_err"] = (out["vol_cand"] - out["vol_ref"]) / out["vol_ref"] if out["vol_ref"] > 0 else None
    if probes:
        out["probes"] = {"solid": [g.at(B, p) for p in probes.get("solid", [])],
                         "empty": [not g.at(B, p) for p in probes.get("empty", [])],
                         "ref_solid": [g.at(A, p) for p in probes.get("solid", [])],
                         "ref_empty": [not g.at(A, p) for p in probes.get("empty", [])]}
    return out
