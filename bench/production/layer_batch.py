"""Intra-frame sharing for render layers. No persistent cache or image reuse."""

from collections import defaultdict
from pathlib import Path


def enabled_objects(root):
    """Follow render exclusions, including links through more than one collection."""
    if root.exclude or root.collection.hide_render:
        return
    for obj in root.collection.objects:
        if not obj.hide_render:
            yield obj
    for child in root.children:
        yield from enabled_objects(child)


def static_emitter(obj, layer):
    """Only isolated, unmodified boxes have a view-independent local mesh."""
    if (obj.type != "MESH" or len(obj.data.vertices) != 8 or obj.parent or obj.modifiers
            or obj.constraints or obj.animation_data or obj.data.animation_data or obj.data.shape_keys
            or obj.is_instancer or obj.particle_systems or obj.rigid_body):
        return False
    import emissive_fields
    return emissive_fields.capture(obj, obj.matrix_basis, layer, [])


def signature(scene, layer):
    # The source scene is open and immutable for this frame. Never reuse a
    # previous frame's depsgraph, or coalesce deformations and pass overrides.
    if layer.use_pass_vector or layer.material_override or layer.world_override:
        return ("isolated", layer.name)
    members = set(enabled_objects(layer.layer_collection))
    regular = frozenset(o.as_pointer() for o in members if not static_emitter(o, layer))
    settings = tuple(getattr(layer, name, True) for name in
                     ("use_sky", "use_solid", "use_strand", "use_volumes", "use_motion_blur"))
    return scene.as_pointer(), scene.frame_current, scene.frame_subframe, regular, settings


def groups(scene):
    batches = defaultdict(list)
    for index, layer in enumerate(scene.view_layers):
        if layer.use:
            batches[signature(scene, layer)].append(index)
    return list(batches.values())


def volume_edits(primary, alternate, original, subset=False):
    """Keep the evaluated emitter list, minus excluded volumes, plus static additions."""
    src = set(enabled_objects(primary.layer_collection))
    dst = set(enabled_objects(alternate.layer_collection))
    if not all(static_emitter(o, primary if o in src else alternate) for o in (dst - src if subset else src ^ dst)):
        raise ValueError("non-volume change between sibling layers")
    import emissive_fields
    removed = {o.name for o in src - dst}
    # Camera flags can change even when an emitter belongs to both layers.
    changed = {o for o in src & dst if static_emitter(o, primary)
               and o.indirect_only_get(view_layer=primary) != o.indirect_only_get(view_layer=alternate)}
    removed.update(o.name for o in changed)
    result = [entry for entry in original if entry[0]["name"] not in removed]
    for obj in sorted(dst - src | changed, key=lambda o: o.name_full):
        if not emissive_fields.capture(obj, obj.matrix_basis, alternate, result):
            raise RuntimeError("unsupported volume change")
    return result


def variants(scene, primary, job, lights):
    from layer_capture import LayerCapture
    out = {}
    for request in job.get("siblings", []):
        layer = scene.view_layers[request["view_layer"]]
        subset = request.get("subset", False)
        if subset:
            from holdout_batch import candidate
            if not candidate(scene, primary, layer):
                continue
        elif layer == primary or signature(scene, layer) != signature(scene, primary):
            raise ValueError("incompatible layer geometry")
        path = Path(request["out"])
        alternate = LayerCapture(scene, layer, {"lights": lights}, None)
        if subset:
            alternate.members = set(enabled_objects(layer.layer_collection))
        out[path] = alternate
    return out


def finish_variants(views, primary, result, emission_queue):
    import json
    import emissive_fields
    for folder, capture in views.items():
        capture.links = primary.links
        capture.finish()
        spec = dict(result, **capture.result)
        spec.pop("emissive_fields", None)
        subset = capture.members is not None
        if subset:
            from holdout_batch import reduce_spec
            if not reduce_spec(spec, {obj.name for obj in capture.members}):
                continue
        folder.mkdir(parents=True, exist_ok=False)
        queue = volume_edits(primary.layer, capture.layer, emission_queue, subset)
        emissive_fields.finish(queue, spec, folder)
        (folder / "scene.json").write_text(json.dumps(spec, indent=2))



def link_world(source, dest):
    import os
    folder, env = source
    result = dict(env)
    for name in ("world.hdr", "camera.hdr"):
        file = folder / name
        if file.exists():
            os.link(file, dest / name)
    if "hdri_path" in result and Path(result["hdri_path"]) == folder / "world.hdr":
        result["hdri_path"] = str(dest / "world.hdr")
    return result
