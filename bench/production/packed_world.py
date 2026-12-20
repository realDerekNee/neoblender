"""Preserve linear Radiance texels when the world graph is an identity lookup."""


def _source(socket, node_type, output):
    if not socket.is_linked or len(socket.links) != 1:
        return None
    link = socket.links[0]
    node = link.from_node
    if link.is_muted or not link.is_valid or node.mute or node.type != node_type:
        return None
    return node if link.from_socket.name == output else None


def _identity(socket):
    if not socket.is_linked:
        return True
    mapping = _source(socket, "MAPPING", "Vector")
    if mapping:
        if mapping.vector_type != "POINT":
            return False
        for name, value in (("Location", 0), ("Rotation", 0), ("Scale", 1)):
            param = mapping.inputs[name]
            if param.is_linked or tuple(param.default_value) != (value,) * 3:
                return False
        socket = mapping.inputs["Vector"]
    return _source(socket, "TEX_COORD", "Generated") is not None


def packed_world_hdr(bg):
    """None falls back to the evaluated panorama, including any color conversion."""
    if bg.type != "BACKGROUND" or bg.mute:
        return None
    strength = bg.inputs["Strength"]
    if strength.is_linked or strength.default_value != 1.0:
        return None
    tex = _source(bg.inputs["Color"], "TEX_ENVIRONMENT", "Color")
    if not tex or tex.projection != "EQUIRECTANGULAR" or tex.interpolation != "Linear":
        return None
    if not _identity(tex.inputs["Vector"]):
        return None
    image = tex.image
    if (
        not image or image.source != "FILE" or image.file_format != "HDR"
        or image.colorspace_settings.name != "Linear Rec.709"
        or image.is_dirty or image.is_multiview or len(image.packed_files) != 1
    ):
        return None
    # Keep the same resolution and memory ceiling as the normal world bake.
    width, height = image.size
    if width != 2 * height or not 8 <= width <= 1024:
        return None
    if image.packed_file.size > width * height * 8 + 4096:
        return None
    data = image.packed_file.data
    head, blank, pixels = data.partition(b"\n\n")
    if not blank or not head.startswith((b"#?RADIANCE\n", b"#?RGBE\n")):
        return None
    if b"FORMAT=32-bit_rle_rgbe" not in head.splitlines():
        return None
    if not pixels.startswith(f"-Y {height} +X {width}\n".encode()):
        return None
    return data
