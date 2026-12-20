"""Restore the exact relative dependencies present in the Studio shot bundle.

Never extract a .blend, run a script, create a placeholder, or alter an image.
"""

import hashlib
import zipfile
from pathlib import Path

DIRECTORY = Path("target/huge/r3/assets")
SOURCE = "https://studio.blender.org/download-source/files/f5/f51c6aa3196140f4a38c7d9cdbcf1045/f51c6aa3196140f4a38c7d9cdbcf1045.zip"
BUNDLE = "04db21ed26173fda91fde59950663a8de7f8cb11dbb38282e63387735494a88a"
MAPS = {
    "chars/maps/agent_face_bump.png": "cbe136e66372f56fd4cd48073a15f1e0fd5a359fa0fcd2cdf17812615d5d2f56",
    "chars/maps/agent_face_color.png": "2c778606d5f993b217743c7d34be451ce2496dc23e79bb9dff40b257dd04e08f",
    "chars/maps/agent_face_spec.png": "040d3bc43440649209cd5765f0afd1c91f47208bec9cfe3694f6167348fa66b8",
    "maps/brushes/Dirt_Patch_512.png": "9ce2a6202d1923cb97f539071532d268bcfb16b9555952d0c5e53c4ae4a3cfac",
    "chars/maps/generic_scratches.png": "3ec5c8f3126a850b41afb7c3b0e64b1b8f57c902e38f92a8baa734593c424f2a",
    "maps/brushes/guilder_ornament.png": "14082459cb45e458b8abaaa27188ceef1a84d4da1f54e206befc394ffa3aaa54",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(folder):
    for name, sha in MAPS.items():
        path = folder / "__" / "lib" / name
        if not path.resolve().is_relative_to(folder.resolve()) or digest(path) != sha:
            raise ValueError(f"unexpected Studio dependency {name}")
    if (folder / "__/lib/chars/maps/agent_face_bruises_color.png").exists():
        raise ValueError("Unverified extra dependency")
    return MAPS


def install(folder):
    archive = folder / "shot.zip"
    if digest(archive) != BUNDLE:
        raise ValueError("Studio bundle mismatch")
    with zipfile.ZipFile(archive) as z:
        for name, sha in MAPS.items():
            (member,) = [m for m in z.namelist() if m.endswith("/__/lib/" + name)]
            target = folder / "__" / "lib" / name
            if not target.resolve().is_relative_to(folder.resolve()):
                raise ValueError("linked directory")
            data = z.read(member)
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(name)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(data)
    print(*verify(folder), sep="\n")


if __name__ == "__main__":
    install(DIRECTORY)
