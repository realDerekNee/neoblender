from edit18 import *
def box(s):
    s=rep(s,'def mesh_object(o, mesh):','''def scalar_vertices(mat, mesh, positions):
    # Share the static non-color scalar BOX validator and sampler with
    # production. Never change the evaluated mesh (it may back other instances).
    production = str(Path(__file__).resolve().parents[1] / "production")
    sys.path.insert(0, production)
    try:
        from surface_maps import displaced_points, displacement_graph
    finally:
        sys.path.pop(0)
    field = displacement_graph(mat, None)
    if field is None:
        raise ValueError("unevaluated true displacement " + mat.name)
    local = displaced_points(positions, data(mesh.vertices, "normal", 3), field)
    if local.shape != positions.shape or not np.isfinite(local).all():
        raise ValueError("invalid BOX vertex displacement")
    stats["scalar_box"] = stats.get("scalar_box", 0) + len(local)
    return np.ascontiguousarray(local, dtype="<f4")


def mesh_object(o, mesh):''')
    s=rep(s,'        rest = from_rest(', '        local = p\n        rest = from_rest(')
    s=rep(s,'''            raise ValueError("unevaluated true displacement " + mat.name)
        idx = loops.ravel()''','''            if graph.get("original_coordinates") and rest is None:
                raise ValueError("missing undeformed coordinates")
            local = scalar_vertices(mat, mesh, p)
        idx = loops.ravel()''')
    s=rep(s,'            batch.submit(record, loops, None, None, False, tex, local=True)','''            span = record if local is p else (local, *record[1:])
            batch.submit(span, loops, None, None, False, tex, local=True)''')
    return rep(s,'np.column_stack([p[cn[idx]], normals[idx], tex])','np.column_stack([local[cn[idx]], normals[idx], tex])')
edit('falloff','box',{'bench/huge/instanced.py':box})
