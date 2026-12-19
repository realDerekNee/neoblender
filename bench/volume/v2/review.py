"""Nine unmarked pairs. Keep the source key out of the archive."""

import hashlib
from io import BytesIO
from pathlib import Path
import secrets
import sys
import zipfile

from PIL import Image
from lease import root, canonical
from evidence import table


def encode(path):
    im = Image.open(path).convert("RGB")
    assert im.size == (1920, 1080)
    # Drop engine-specific encoding metadata, never change RGB samples.
    im.info.clear()
    mem = BytesIO()
    im.save(mem, format="PNG", compress_level=4)
    mem.seek(0)
    assert Image.open(mem).tobytes() == im.tobytes()
    return mem.getvalue()


def package(out):
    out.mkdir(exist_ok=True, parents=True)
    key = out / "review-key.csv"
    path = out / "NeoBlender-AB.zip"
    rows = []
    with zipfile.ZipFile(path, "x", zipfile.ZIP_STORED) as archive:
        archive.writestr(
            "说明.txt",
            "每组为同一机位的两张 1920 × 1080 图。请用相同缩放并排看，也可以在同一窗口以 100% 交替查看。记录你认为来自 Cycles 的一张、信心和判断依据，最后再看单独的答案表。第 36 帧参考为 2048 spp，第 1、60 帧为 1024 spp，均无降噪。\n",
        )
        for name in ("phone", "perfume", "stage"):
            for frame in (1, 36, 60):
                prefix = f"{name}-{frame:02d}"
                native = root / "film" / name / f"{frame-1:03d}.png"
                center = frame == 36
                samples = 2048 if center else 1024
                ref = root / "hero" / name if center else root / "check" / prefix
                assert canonical(native.with_suffix(".nb")) == canonical(
                    ref / ((name if center else prefix) + ".nb")
                )
                sources = [("NeoBlender", native), ("Cycles", ref / f"reference-{samples}.png")]
                if secrets.randbelow(2):
                    sources.reverse()
                for letter, (engine, src) in zip("AB", sources):
                    buffer = encode(src)
                    label = f"{prefix}/{letter}.png"
                    archive.writestr(label, buffer)
                    rows.append(dict(file=label, engine=engine, sha256=hashlib.sha256(buffer).hexdigest()))
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None and len(archive.namelist()) == 19
    table(key, rows)


if __name__ == "__main__":
    package(Path(sys.argv[1]))
