"""Legacy Blender PATH hair on the evaluated render depsgraph.

Port of the path reader in explore/huge-scenes b0bb0a4. The production
backend uses linear Metal controls, so no Catmull-Rom end padding is needed.
"""
import numpy as np

from node_graph import Compiler, require


def controls(coords, settings, scale):
    steps = coords.shape[1]
    # Past a short child's last knot Blender RNA returns zero. Clamp just
    # the tail, preserving a valid strand passing through the world origin.
    ends = np.max(np.where(np.any(coords != 0.0, axis=2), np.arange(steps), 0), axis=1)
    if np.any(ends < steps - 1):
        coords = np.take_along_axis(coords, np.minimum(np.arange(steps), ends[:, None])[:, :, None], 1)
    length = np.zeros(coords.shape[:2], np.float32)
    length[:, 1:] = np.linalg.norm(np.diff(coords, axis=1), axis=2).cumsum(axis=1)
    u = length / np.maximum(length[:, -1:], 1.0e-12)
    s = settings
    exponent = 1.0 + s.shape if s.shape < 0 else 1.0 / max(1.0 - s.shape, 1.0e-6)
    radius = 0.5 * s.radius_scale * scale * (
        s.tip_radius + (s.root_radius - s.tip_radius) * np.maximum(1.0 - u, 0) ** exponent
    )
    if s.use_close_tip:
        radius[u >= 1.0] = 0
    good = length[:, -1] > 1.0e-8
    return np.concatenate([coords, radius[:, :, None]], axis=2).astype("<f4", copy=False), good


def material(mat, out, pool):
    key = mat.name_full + " [strand program]"
    if key not in pool.table:
        compiler = Compiler(out, pool.node_images)
        compiler.strand_inputs = True
        output = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output
                       and n.target in ("ALL", "CYCLES")), None)
        require(output and output.inputs[0].is_linked, "missing curve surface")
        program = compiler.compile(output.inputs[0].links[0].from_node, mat)
        require(any(k in (14, 15) for k, _, _ in compiler.leaves), "no fiber closure")
        require(not compiler.attribute, "missing strand attribute binding")
        require(not any(op[0] == "strand" and op[1] == 2 for op in compiler.ops), "strand length not bound")
        program["node_instance"] = [[0.0] * 4 for _ in range(11)]
        for k in range(3):
            program["node_instance"][k][k] = program["node_instance"][k+8][k] = 1.0
        pool.table[key] = program
        pool.audit[key] = dict(path="strand-nodes", approximations=compiler.issues,
                               ops=len(compiler.ops), leaves=[x[0] for x in compiler.leaves])
    return key


class Strands:
    def __init__(self):
        self.roots = []
        self.systems = []
        self.count = 0

    def capture(self, o, out, result, pool, shape):
        for ps in o.particle_systems:
            s = ps.settings
            if s.type != "HAIR" or s.render_type != "PATH":
                continue
            md = next((m for m in o.modifiers if m.type == "PARTICLE_SYSTEM" and m.particle_system == ps), None)
            if not md or not md.show_render:
                continue
            parents = len(ps.particles)
            first = parents if ps.child_particles else 0
            count = len(ps.child_particles) or parents
            steps = (1 << s.render_step) + 1
            if not count:
                continue
            mat = o.material_slots[s.material-1].material
            key = material(mat, out, pool)
            require(not result["curves"] or (result["curve_material"] == key and
                    result["points_per_strand"] == steps), "mixed curve sets")
            require((self.count + count) * steps <= 24_000_000, "shared desktop curve point budget")
            print("PATH_HAIR", o.name, s.name, parents, count, steps, flush=True)
            scale = sum(abs(v) for v in o.matrix_world.to_scale()) / 3.0
            mesh = o.data
            uv = next((j for j, layer in enumerate(mesh.uv_layers) if layer.active_render), 0)
            named = pool.table[key]["node_graph"].get("uv_name")
            if named:
                uv = mesh.uv_layers.find(named)
                require(uv >= 0, "missing strand root UV")
            batch = max(64, 262144 // steps)
            prior = self.count
            co = ps.co_hair
            with (out / "curves.bin").open("ab" if prior else "wb") as f:
                for start in range(first, first + count, batch):
                    ids = range(start, min(start + batch, first + count))
                    points = np.asarray([tuple(co(object=o, particle_no=i, step=j)) for i in ids
                                         for j in range(steps)], np.float32).reshape(len(ids), steps, 3)
                    data, good = controls(points, s, scale)
                    data[good].tofile(f)
                    roots = np.zeros((len(ids), 2), "<f4")
                    if mesh.uv_layers:
                        roots[:] = [tuple(ps.uv_on_emitter(md, particle=ps.particles[0], particle_no=i, uv_no=uv))
                                    for i in ids]
                    self.roots.append(roots[good])
                    self.count += int(good.sum())
            self.systems.append(dict(object=o.name, system=s.name, parents=parents, paths=count,
                                     exported=self.count-prior, transform_scale=scale))
            if self.count:
                result.update(curves=self.count, points_per_strand=steps, curve_material=key,
                              curve_shape=shape, path_hair=self.systems)

    def finish(self, out):
        if self.count:
            with (out / "curves.bin").open("ab") as f:
                for roots in self.roots:
                    roots.tofile(f)
