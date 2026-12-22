# R26 第一批渲染候选 · 本地校验

**暂存，未交 Studio。** 等 DK 转来 `explore/instanced-throughput` 第二次报告，合入并重新验证后再生成交付版。本包不设冻结号，不排票，不替换已有的 `R26-References.zip` 或其缓存。压缩包内 `bench/unified/README.md` 保留 `a92b32cc` 的参考生成说明，其中版本状态和压缩包名只适用于原参考包。

|文件|用途|
|---|---|
|`R26-Studio.zip`|`bb9edc39ddd1226de3e3a2abb271d29ac8b69fc4` 源码及测量器，含七笔渲染候选，未含吞吐线第二轮|
|`R22-inputs.zip`|沿用 90 个开发输入，校验值与 R26 参考包相同|
|`R26-SHA256SUMS`|校验这两个文件，请在本目录下使用|
|`REPORT.md` 和 `ports.json`|变更、冲突、待测风险和逐笔撤回对应关系|
|`OFFLINE.json` 和 `isolated-checks.json`|本次离线检查、隔离构建清单|

## 在本机复核

在本地包目录下用已备好 NumPy、Pillow、SciPy 的 Python 3.12 和 clang++ 执行。以下命令不启动 Blender、Metal 或 GPU 队列。

```sh
set -eu
HERE="$PWD"
shasum -a 256 -c R26-SHA256SUMS
LAB=$(mktemp -d "$HERE/.check.XXXXXXXX")
unzip -q R26-Studio.zip -d "$LAB"
cd "$LAB/NeoBlender-bb9edc39ddd1"
unzip -q "$HERE/R22-inputs.zip"
mkdir .tmp
export TMPDIR="$PWD/.tmp"
python3.12 -B -c 'import sys; sys.path.insert(0,"bench/unified"); import run; assert run.source_tree()=="bb9edc39ddd1226de3e3a2abb271d29ac8b69fc4"; print(run.check_assets(run.ROOT/"inputs"))'
python3.12 -B bench/unified/run.py plan
python3.12 -B -m unittest discover -s bench/unified
python3.12 -B "$HERE/host_probes.py"
python3.12 -B "$HERE/cache_roundtrip.py"
```

## 交付版仍需完成的验证

在 DK 安排之后，用最终合并版在目标 Studio 本机构建预编译库，独立验证 Metal 的矩形灯、有限范围和辅助图三个设备探针，核查源码回放、实际命令耗时和物理项。确认 Blender 5.3.0 `02f0899d78e3`、参考缓存键、测量工程和成片控制一致。沿用 `a92b32cc` 的逐票、逐种子与逐框规则。参考和计时分开，短片画质按 19 帧抽样验收，计时 181 帧。正式结果使用新目录。冻结前保持四个留出工程封存。
