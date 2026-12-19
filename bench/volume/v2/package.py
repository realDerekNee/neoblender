"""Pack only reusable shot data. Keep EXR sample buffers and logs out of delivery."""

import hashlib, re
from pathlib import Path
import sys, zipfile
from products import shot
from lease import canonical, root

out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
source = root / "editable"
names = ("phone", "perfume", "stage")
paths = [source / (n + ".blend") for n in names]
grids = [source / "smoke" / f"plume_{i:04d}.vdb" for i in range(1, 61)]
assert len({hashlib.sha256(p.read_bytes()).digest() for p in grids}) == 60

notes = """NeoBlender 光与雾   /   1920 × 1080   /   24 fps
三个工程各 60 帧，打开时停在第 36 帧。镜头设计为无声产品特写。
请解压整个目录后用 Blender 5.3 打开 .blend 文件。舞台工程通过相对路径读取 smoke 目录，移动时请一并保留。
工程使用 Cycles，默认 256 spp，不开启自动降噪。切换机器时请选择自己的渲染设备。
交付的 ProRes 由 NeoBlender 原生 Metal 路径渲染。工程便于改动灯位、相机和造型，直接按 F12 得到的是 Cycles 渲染。
native 下保存每一帧的 NeoBlender 场景。000.nb 到 059.nb 对应 Blender 第 1 到 60 帧。
使用 explore/volume-light 分支的 bench/volume/v2 脚本可复现。外雾、透明空间和液体的边界采用轴对齐长方体近似。
"""
path = out / "NeoBlender-Editable.zip"
with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
    archive.writestr("说明.txt", notes)
    for p in paths + grids:
        archive.write(p, p.relative_to(source))
    for n in names:
        for i in range(60):
            text = shot(n, i / 59)
            p = root / "source" / n / f"{i:03d}.nb"
            # The Cycles export precedes the final native proposal choice.
            # These settings do not alter geometry, lights, or the physical medium.
            assert canonical(p) == re.sub(r"smoke_steps=\d+", "smoke_steps=X", text)
            archive.writestr(f"native/{n}/{i:03d}.nb", text)
with zipfile.ZipFile(path) as archive:
    assert len(archive.namelist()) == 244 and archive.testzip() is None
print(path, path.stat().st_size)
