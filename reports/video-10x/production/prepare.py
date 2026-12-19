"""Make NeoBlender's WebP-only OpenUniverse GLB readable by its native PNG/JPEG importer."""

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path


def prepare(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "scene.json").write_bytes((src / "scene.json").read_bytes())
    glb = (src / "scene.raw.glb").read_bytes()
    size, kind = struct.unpack_from("<II", glb, 12)
    assert glb[:4] == b"glTF" and kind == 0x4E4F534A
    doc = json.loads(glb[20 : 20 + size])
    body = glb[28 + size :]
    for i, image in enumerate(doc["images"]):
        if image.get("mimeType") != "image/webp":
            continue
        view = doc["bufferViews"][image.pop("bufferView")]
        a = view.get("byteOffset", 0)
        payload = body[a : a + view["byteLength"]]
        name = f"atlas-{i}.png"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "webp_pipe",
                "-i",
                "-",
                "-frames:v",
                "1",
                "-pix_fmt",
                "rgba",
                "-compression_level",
                "2",
                dst / name,
            ],
            input=payload,
            check=True,
        )
        image.update(uri=name, mimeType="image/png")
    for texture in doc["textures"]:
        ext = texture.get("extensions", {})
        if "EXT_texture_webp" in ext:
            texture["source"] = ext.pop("EXT_texture_webp")["source"]
            if not ext:
                del texture["extensions"]
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in doc and "EXT_texture_webp" in doc[key]:
            doc[key].remove("EXT_texture_webp")
            if not doc[key]:
                del doc[key]
    meta = json.dumps(doc, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    blob = (
        struct.pack("<4sIIII", b"glTF", 2, 28 + len(meta) + len(body), len(meta), kind)
        + meta
        + glb[20 + size :]
    )
    (dst / "scene.raw.glb").write_bytes(blob)
    print(src, hashlib.sha256(glb).hexdigest(), len(doc["images"]), flush=True)


if __name__ == "__main__":
    lib, out = map(Path, sys.argv[1:])
    for name, folder in [("monster", "monster-under-the-bed2"), ("classroom", "classroom3")]:
        prepare(lib / folder / "web", out / name)
