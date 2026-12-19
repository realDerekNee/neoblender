"""Pack all H.264 probes and lossless inputs for the identified comparisons."""

from io import BytesIO
from hashlib import sha256
import sys
from zipfile import ZipFile
from PIL import Image

from assess6 import here, table, trial, tmp, cases


def pack(raw_tags):
    tags = [r["tag"] for r in table(here / "summary.csv") if r["scene"] == "classroom" and r["speed"]]
    assert raw_tags and set(raw_tags).issubset(tags)
    with ZipFile(here / "exports.zip", "w") as dst:
        dst.writestr("raw.txt", "\n".join(raw_tags) + "\n")
        for tag in tags:
            for scene, ids in cases.items():
                for i in ids:
                    row, _ = trial(tag, scene, i)
                    src = tmp / tag / row["name"]
                    encoded = src.read_bytes()
                    assert sha256(encoded).hexdigest() == row["sha256"]
                    dst.writestr(f"{tag}/{src.name}", encoded)
                    if tag in raw_tags:
                        raw = src.with_suffix(".rgba").read_bytes()
                        assert sha256(raw).hexdigest() == row["rgba"]
                        rgba = Image.frombytes("RGBA", (1920, 1080), raw)
                        assert rgba.getchannel("A").getextrema() == (255, 255)
                        png = BytesIO()
                        rgba.convert("RGB").save(png, format="PNG", compress_level=4)
                        dst.writestr(f"{tag}/{src.stem}.png", png.getvalue())


if __name__ == "__main__":
    pack(sys.argv[1:])
