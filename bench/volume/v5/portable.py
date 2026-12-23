"""Package and recheck only the raw values needed to reproduce the offline event comparison."""

from pathlib import Path
import json, sys, tempfile, zipfile, subprocess
from references import root, base, v
from events import folder

out = Path(sys.argv[1]).resolve()
path = out / "Boundary-replay.zip"
expected = ["events.json", "boundaries.csv", "routes.csv"]
with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
    z.writestr(
        "说明.txt",
        """NeoBlender · P10 末段边界事件复算
在解压目录里用装有 NumPy 的 Python 3 运行以下命令即可，无需 GPU。
python3 test_replay.py
python3 replay.py result
expected 中是原机计算结果，跨平台浮点末位允许不同。
八个场景的 .rays 包含光路在最后一个散射或表面顶点出发直至命中矩形光源的记录。
.new 是 Rust 对相同记录的重放，.aov 是图像能量分母。scene.json 仅保留环境与体积几何，不能独立渲染全图。
off 只关闭边界缩放，on 为原来两条近似，replay 为 float64 依次处理全部边界。
数值限于该项直达光贡献。既不重采相机到最后顶点，也不外推成每个画面的整体误差。
""",
    )
    for f in ["replay.py", "test_replay.py"]:
        z.write(v / f, f)
    for f in expected:
        z.write(out / "proof" / f, "expected/" + f)
    scenes = sorted(folder.glob("*.aov"))
    assert len(scenes) == 8
    for aov in scenes:
        for suffix in (".aov", ".new", ".rays"):
            f = aov.with_suffix(suffix)
            z.write(f, f.as_posix())
        src = root / "hero" / aov.stem / "scene.json"
        env = json.loads(src.read_text())["environment"]
        z.writestr(src.as_posix(), json.dumps(dict(environment=env)))
with tempfile.TemporaryDirectory(dir=base) as temp:
    d = Path(temp)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        z.extractall(d)
    for args in [["test_replay.py"], ["replay.py", "result"]]:
        subprocess.run([sys.executable, "-E", *args], cwd=d, check=True)
    for f in expected:
        assert (d / "result" / f).read_bytes() == (d / "expected" / f).read_bytes(), f
