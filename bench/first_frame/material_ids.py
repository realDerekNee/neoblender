"""Material append from bench/first_frame/blender_host.py, 5258a25b."""


def load_materials(bpy, path):
    """A fresh UV host needs only local materials and their dependencies."""
    with bpy.data.libraries.load(path, link=False) as (source, target):
        names = list(source.materials)
        # Factory materials can otherwise cause a numeric suffix. Never do this
        # in a host that has opened a user file.
        for m in bpy.data.materials:
            if m.name in names:
                m.name = ".NB factory " + m.name
        target.materials = names[:]
    if not names or [m and m.name_full for m in target.materials] != names:
        raise ValueError("ambiguous or missing local material")
    return len(names)
