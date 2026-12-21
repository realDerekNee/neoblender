"""Evaluate supported material displacement on a shared mesh before BLAS construction."""
import sys
from pathlib import Path

import numpy as np


def needs_displacement(material):
    if material.displacement_method == "BUMP" or not material.node_tree:
        return False
    output = material.node_tree.get_output_node("CYCLES")
    return bool(output and output.inputs["Displacement"].is_linked)


def displace_mesh(points, corners, groups, vertex_normals):
    """Use evaluated object-space positions and keep smooth normals for BOTH.

    Vertex ownership is independent of the number of triangle corners or
    instances. All incident faces use the same position, including boundaries
    with non-displaced material slots. Never mutate the mesh cache.
    """
    result = points
    count = 0
    for material, loops in groups:
        if not needs_displacement(material):
            continue
        if result is points:
            sys.path.append(str(Path(__file__).resolve().parents[1] / "production"))
            try:
                from surface_maps import displaced_points, displacement_graph
            finally:
                sys.path.pop()
            normals = vertex_normals()
            result = points.copy()
            assigned = np.zeros(len(points), dtype=bool)
        graph = displacement_graph(material, limit=None)
        if graph is None:
            raise ValueError("unevaluated true displacement " + material.name)
        indices = np.unique(corners[loops])
        delta = displaced_points(points[indices], normals[indices], graph)
        if not np.all(np.isfinite(delta)):
            raise ValueError("nonfinite displacement " + material.name)
        overlap = assigned[indices]
        if np.any(overlap) and not np.array_equal(result[indices[overlap]], delta[overlap]):
            raise ValueError("conflicting displacements on shared vertices " + material.name)
        result[indices] = delta
        assigned[indices] = True
        count += int((~overlap).sum())
    return result, count
