"""The same frozen inputs as takes.py, compiled into portable, editable scenes."""

from pathlib import Path
import os, subprocess, json, sys, zipfile, shutil
from lease import run, examples, blender, root
from takes import film, base, here

folder = base / "export" / "Mesh-Studies"
folder.mkdir(exist_ok=True, parents=True)
for name in ["flask", "profile", "crescent"]:
    src = film / name / "035.nb"
    assert src.read_bytes() == (here / (name + ".nb")).read_bytes()
    shutil.copyfile(src, folder / (name + ".nb"))
    ir = subprocess.check_output([examples / "volume_ir", src], env=dict(os.environ, RAYON_NUM_THREADS="2"))
    if name == "crescent":
        assert json.loads(ir) == json.loads((root / "hero/crescent/scene.json").read_text())
    (folder.parent / f"{name}.json").write_bytes(ir)
out = run(
    [
        blender,
        "-b",
        "--factory-startup",
        "-t",
        2,
        "--python-exit-code",
        1,
        "--python",
        here / "portable.py",
        "--",
        folder,
    ],
    base / "export.log",
)
print(out[-460:])
assert out.count("Verified ") == 3
(folder / "说明.txt").write_text(
    "三个独立的 1920 × 1080 单帧工程。请保持 density 与 profile.blend 同级。切面瓶、侧面剪影为开发样例，crescent 为留出的第三轮测试。原始场景同时保存在对应 .nb 文件中。Blender 5.3 工程默认 256 spp，报告中的盲测参考为八批独立 256 spp 线性合成。修改玻璃或剪影后请重新从 .nb 编译体积边界及 VDB，体积不会随网格在 Blender 里自动变形。\n"
)
files = sorted(
    [*folder.glob("*.blend"), *folder.glob("*.nb"), *folder.glob("density/*.vdb"), folder / "说明.txt"]
)
assert len(files) == 8
p = Path(sys.argv[1]) / "Mesh-Studies.zip"
with zipfile.ZipFile(p, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
    for item in files:
        z.write(item, item.relative_to(folder.parent))
with zipfile.ZipFile(p) as z:
    assert not z.testzip()
