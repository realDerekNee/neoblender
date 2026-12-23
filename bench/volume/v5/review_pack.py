"""Provide matched, metadata-free full frames and a separate answer key."""

from edition import current as output_folder
from pathlib import Path
from io import BytesIO
import zipfile, secrets, hashlib, sys
from references import key, names, frames, base, root
from audit import crops
from evidence import table
from plates import regions
from review import encode


def pack(out, available=None):
    results = []
    by_frame = [(n, i) for n in names for i in frames]
    if available is not None:
        assert available and set(available) <= set(by_frame)
        by_frame = [k for k in by_frame if k in available]
    count = len(by_frame)
    archive = out / f"Review-{count}.zip"
    secrets.SystemRandom().shuffle(by_frame)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_STORED) as z:
        z.writestr(
            "对照方法.txt",
            f"{count} 组同场景、同相机的 1080p 静帧。每组 A、B 的顺序单独随机。每组含全幅和同一位置的 200% 最近邻局部，未改色。局部位置在同一镜头各帧上固定，产品会移动。建议先在同一显示器 100% 查看全幅，再以 100% 显示已放大的局部，记录哪张是 Cycles、理由与信心，最后查看独立答案表。\n",
        )
        for j, (n, i) in enumerate(by_frame, 1):
            native = base / output_folder / n / f"{i-1:03d}.png"
            ref = root / "hero" / key(n, i) / "reference-2048.png"
            choices = [("native", native), ("cycles", ref)]
            if secrets.randbelow(2):
                choices.reverse()
            for letter, (source, p) in zip("AB", choices):
                data = encode(p)
                z.writestr(f"{j:02d}/{letter}.png", data)
                x, y, _ = regions[n][0]
                buf = BytesIO()
                piece = crops(p, (x, y, ""), 384, 216)
                piece.info.clear()
                piece.save(buf, format="PNG", compress_level=4)
                z.writestr(f"{j:02d}/{letter}-200.png", buf.getvalue())
                results.append(
                    dict(
                        pair=j,
                        letter=letter,
                        source=source,
                        scene=n,
                        frame=i,
                        x=x,
                        y=y,
                        sha256=hashlib.sha256(data).hexdigest(),
                    )
                )
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == 1 + 4 * count and z.testzip() is None
    table(out / "review-key.csv", results)


if __name__ == "__main__":
    pack(Path(sys.argv[1]))
