"""Translate only closures that the original two-level exporter rejects."""
from functools import lru_cache
from types import SimpleNamespace

from compat_math import pair_coefficients, particle_index, particle_random
from atlas_surface import Surface
from node_graph import Unsupported, require


@lru_cache(maxsize=None)
def warn(reason):
    print("COMPAT_WARNING", reason, flush=True)


class Extended(Surface):
    def note(self, msg):
        if msg not in self.issues:
            self.issues.append(msg)
            warn(msg)

    def compile(self, n, mat):
        linked = [a for a in mat.node_tree.nodes if a.type == "OUTPUT_MATERIAL"
                  and a.is_active_output and a.inputs["Displacement"].is_linked]
        active = next((i for i in mat.node_tree.nodes if i.type == "OUTPUT_MATERIAL" and i.is_active_output
                       and i.target in {"ALL", "CYCLES"} and i.inputs[0].is_linked
                       and i.inputs[0].links[0].from_node == n), None)
        null_volume = (active and active.inputs[1].is_linked and
                       active.inputs[1].links[0].from_node.type.startswith("BSDF_"))
        if not null_volume and (not linked or mat.displacement_method == "DISPLACEMENT"):
            return super().compile(n, mat)
        # The original lowering only permits bump on a single surface. Keep
        # each closure's normal and share the height derivatives across lobes.
        output = active or linked[0]
        if null_volume:
            self.note("surface-only BSDF produces no extinction on a Volume socket")

        class Sockets:
            def __getitem__(self, key):
                if null_volume and isinstance(key, slice):
                    return [output.inputs[0], SimpleNamespace(is_linked=False)][key]
                if key == "Displacement" or null_volume and key == 1:
                    return SimpleNamespace(is_linked=False)
                return output.inputs[key]

        proxy = SimpleNamespace(type=output.type, target=output.target,
                                is_active_output=True, inputs=Sockets())
        temp = SimpleNamespace(node_tree=SimpleNamespace(nodes=[proxy]), cycles=mat.cycles)
        result = super().compile(n, temp)
        if not linked:
            return result
        displacement = output.inputs["Displacement"].links[0].from_node
        if displacement.type != "DISPLACEMENT":
            self.note("non-scalar displacement retained as original shading normals")
        else:
            heights = [self.input(displacement.inputs["Height"], k) for k in range(3)]
            scale = self.input(displacement.inputs["Scale"])
            normal = displacement.inputs["Normal"]
            for kind, _, a in self.leaves:
                if kind >= 11:
                    continue
                base = a[2] if a[2] != self.zero else self.coord("Normal")
                if normal.is_linked:
                    base = self.input(normal)
                a[2] = self.emit("bump", [*heights, base, self.one, scale],
                                 2 if displacement.space == "OBJECT" else 0)
            self.note("multi-closure displacement uses local bump differentials")
        result["node_graph"].update(needs=sorted(self.needs), limits=list(self.issues))
        return result

    def output(self, out, shift):
        n = out.node
        if n.type == "PARTICLE_INFO" and out.name in ("Random", "Index"):
            requested = "Particle" + out.name
            if self.needs & ({"ParticleRandom", "ParticleIndex"} - {requested}):
                self.note("multiple particle attributes share one instance channel, secondary uses index zero")
                return self.literal(particle_random(0) if out.name == "Random" else 0)
            if "Random" in self.needs and requested not in self.needs:
                self.note("object and particle random share one placement lane, using parent particle")
            self.needs.add(requested)
            return self.coord("Random", shift)
        if n.type == "OBJECT_INFO" and out.name == "Random" and self.needs & {"ParticleIndex", "ParticleRandom"}:
            self.note("object and particle random share one placement lane, using parent particle")
        if n.type == "NEW_GEOMETRY" and out.name.replace(" ", "") == "RandomPerIsland":
            self.note("Random per Island approximated by stable instance random")
            return self.coord("Random", shift)
        if n.type == "TEX_NOISE" and (n.noise_dimensions != "3D" or n.noise_type != "FBM"):
            self.note(f"{n.noise_dimensions} {n.noise_type} projected to 3D fBM")
            def get(name):
                return self.input(n.inputs[name], shift)
            uv = get("Vector") if n.inputs["Vector"].is_linked else self.coord("Generated", shift)
            if n.noise_dimensions == "1D":
                uv = self.emit("combine", [get("W"), self.zero, self.zero])
            if n.noise_dimensions == "2D":
                uv = self.emit("vector", [uv, self.literal([1, 1, 0]), self.zero, self.zero], 2)
            if n.noise_dimensions == "4D":
                uv = self.emit("vector", [uv, get("W"), self.zero, self.zero], 0)
            return self.emit("noise", [uv, *map(get, ("Scale", "Detail", "Roughness", "Lacunarity", "Distortion"))],
                             int(out.name == "Color") + 2 * int(not n.normalize))
        if n.type == "AMBIENT_OCCLUSION":
            self.note("local AO node approximated by its unoccluded input, ray visibility remains active")
            return self.input(n.inputs["Color"], shift) if out.name == "Color" else self.one
        try:
            return super().output(out, shift)
        except Unsupported as err:
            if not str(err).startswith("unsupported "):
                raise
            self.note(f"{n.type}.{out.name} uses socket default ({err})")
            value = getattr(out, "default_value", 0.0)
            return self.literal(value)

    def shader(self, n, weight, depth=0):
        if n.type == "SUBSURFACE_SCATTERING" and n.falloff != "BURLEY":
            require(len(self.leaves) < 8 and self.lobes < 7, "excess subsurface lobes")
            mode = {"RANDOM_WALK_LEGACY": 1, "RANDOM_WALK": 2, "RANDOM_WALK_SKIN": 3}.get(n.falloff, 2)

            def val(key, default=0.0):
                return self.input(n.inputs[key]) if key in n.inputs else self.literal(default)

            a = [self.zero] * 28
            a[0], a[1] = weight, val("Color")
            if n.inputs["Normal"].is_linked:
                a[2] = val("Normal")
            a[3], a[4] = val("Roughness"), val("IOR", 1.4)
            a[7] = a[11] = a[15] = a[17] = self.one
            a[10], a[22] = self.literal(1.5), self.literal(1.33)
            a[26] = self.emit("scatter", [val("Radius"), val("Scale", 1), self.one])
            a[27] = self.emit("combine", [self.literal(mode), val("Anisotropy"), a[4]])
            self.leaves.append([0, 0, a])
            self.lobes += 2
            self.meta.update(subsurface_weight=1.0, refract_entry=True)
            self.note(f"standalone {n.falloff} via instanced subsurface profile, no dielectric highlight")
            return
        if n.type in {"ADD_SHADER", "MIX_SHADER"} and not all(i.is_linked for i in list(n.inputs)[-2:]):
            self.note("unconnected shader branch contributes zero closure weight")
            factor = self.input(n.inputs[0]) if n.type == "MIX_SHADER" else None
            for k, socket in enumerate(list(n.inputs)[-2:]):
                if socket.is_linked:
                    w = self.emit("weight", [weight, factor], k) if factor is not None else weight
                    self.shader_link(socket, w, depth + 1)
            return
        if n.type == "ADD_SHADER" and not depth:
            parts = {i.links[0].from_node.type: i.links[0].from_node for i in n.inputs if i.is_linked}
            if set(parts) == {"VOLUME_SCATTER", "VOLUME_ABSORPTION"}:
                def pair(node):
                    return self.input(node.inputs["Color"]), self.input(node.inputs["Density"])

                def op(code, a, b):
                    return self.emit("vector", [a, b, self.zero, self.zero], code)

                s = parts["VOLUME_SCATTER"]
                a = [self.zero] * 28
                a[0] = weight
                a[1], a[3], a[5] = pair_coefficients(
                    op, self.zero, self.one, pair(parts["VOLUME_ABSORPTION"]), pair(s)
                )
                a[4] = self.input(s.inputs["Anisotropy"])
                a[7] = self.one
                self.meta["node_transparent"] = True
                self.leaves.append([13, 0, a])
                return
        if n.type in ("BSDF_GLOSSY", "BSDF_GLASS", "BSDF_REFRACTION") and n.distribution not in ("GGX", "MULTI_GGX"):
            self.note(f"{n.type} {n.distribution} approximated with GGX, retaining roughness and IOR")
            n = SimpleNamespace(type=n.type, inputs=n.inputs, distribution="GGX", mute=n.mute)
        return super().shader(n, weight, depth)


class Compatible(Surface):
    def compile(self, n, mat):
        try:
            return super().compile(n, mat)
        except Unsupported as reason:
            warn(f"{mat.name_full} needs compatibility lowering ({reason})")
        # Fresh registers, no partial closures from a failed native compile.
        extended = Extended(self.out, self.images, self.atlas, self.bindings, self.previous)
        result = extended.compile(n, mat)
        self.__dict__.update(extended.__dict__)
        return result


def bind_particles(engine):
    """Feed the evaluated parent ID to the reserved per-placement random lane.

    A dependency graph instance is a borrowed RNA handle. Read its parent
    before advancing. Leave object random untouched for conventional programs.
    """
    render = engine.render
    scope = render.__globals__
    place = scope["place"]

    class Instances:
        def __init__(self, dg):
            self.dg = dg

        def __getattr__(self, key):
            return getattr(self.dg, key)

        @property
        def object_instances(self):
            for instance in self.dg.object_instances:
                self.current = instance
                yield instance
            self.current = None

    def wrapped(self, depsgraph):
        proxy = Instances(depsgraph)

        def place_with_attributes(ids, matrix, obj, random):
            ordinary = []
            for i in ids or ():
                m = scope["materials"][scope["assets"][i]["mat"]]
                needs = m["node_graph"]["needs"]
                if "ParticleRandom" in needs or "ParticleIndex" in needs:
                    if ordinary:
                        place(ordinary, matrix, obj, random)
                        ordinary.clear()
                    index = particle_index(proxy.current)
                    value = particle_random(index) if "ParticleRandom" in needs else index
                    place([i], matrix, obj, value)
                else:
                    ordinary.append(i)
            if ordinary:
                place(ordinary, matrix, obj, random)

        scope["place"] = place_with_attributes
        try:
            return render(self, proxy)
        finally:
            scope["place"] = place

    engine.render = wrapped
