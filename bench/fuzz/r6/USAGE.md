# R6 产品默认档随机复验

本线以 `570c20c0` 为父提交，按远端 `audit/port-r6-fuzz-vs-cycles` 顺序移植。四对稳定补丁 ID 均一致。

| 远端 | 本线 | 内容 |
|---|---|---|
| `91aefb94` | `3917fd3c` | 默认互易材质，取消间接钳位和光泽过滤，光泽反弹上限 8 |
| `606a134f` | `db71a11c` | 归档长焦两帧的最小复现 |
| `8d6db655` | `2f73f326` | 对齐方向性玻璃、光滑镜面及对应复现 |
| `766f09cb` | `7a81a6ec` | 静帧、动画及细化调度保留末次命中 |

[第三轮移植清单](../r3/PORTS.md) 中的 17、19、20 已在本线上。不要重复应用。R6 新默认的材质采用互易模型。方向性材质是参考档的独立消融，不能把其验证数字用于 R6 产品档。

## 重跑

在本仓库根目录，使用 Blender 5、Rust、Xcode 和 Python 3.11+。第二轮 12,000 景母集放在 `.audit/rnd2/open`，已在本机生成的探针无需重建。若解压到新位置，仅做原始数据复核可跳过编译和渲染。共享 GPU 锁由批处理脚本负责，释放后本线至少间隔 30 秒才重新排队。

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER="$(xcrun -f clang)"
python3 bench/fuzz/probe.py shortgap b4cc224 --sss
python3 bench/fuzz/probe.py product6 7a81a6ec --sss
python3 bench/fuzz/product.py .audit/rnd2/open .audit/rnd6/product product6
```

样本按整数编号排序，再用种子 73911 无放回抽取 1,000 景，与 R5 抽样一致。每批最多 500 景。新构建生成 `product6` 与 `control6`，两边的直接钳位、间接钳位和光泽过滤均为 0，光泽上限 8。每个场景两种子，初筛每种子 64 样本，所有未通过项升至 1,024 样本。产品档保留默认体积上限。双黑单列，另加灯的对照只见[第三轮诊断](../r3/REPORT.md)。

## 只读回放

```sh
python3 bench/fuzz/test_product6.py
python3 bench/fuzz/review6.py .audit/rnd2 .audit/rnd6 .audit/r6-results --previous bench/fuzz/r3/product-after.csv
```

没有旧档复判文件时省略 `--previous`。只查看完整的第一阶段可加 `--screen`。正式回放会比对所有原始图、Cycles 实际设置、Neo 环境变量、两种子和快门子帧，核对同一构建及复判样本集合。按主材质汇总的明显偏差是排查入口，仍要用相同输入做消融才能确认原因。

在正式复判后，可用 `python3 bench/fuzz/figures6.py .audit/rnd6 .audit/r6-results` 重建按主材质挑出的空间偏差图。每类只选明显偏差中 NRMSE 最高的一景。每行从左到右是 Cycles、Neo、两端绝对误差、Cycles 种子半差和 Neo 种子半差。后三列均放大四倍，整行共享显示曝光。表中数值来自变换前的线性 RGB。

## 回归子集

[26 个明显偏差的配方](strong.json) 完整保留场景、分辨率、样本数和种子来源。每个键都能独立重放。此处只提供随机原景，尚未逐一缩减。可在仓库根目录使用同一队列与锁重测全部子集。

```sh
PYTHONPATH=bench/fuzz python3 - <<'PY'
from pathlib import Path
from product import measure
from repeat import read
cases=read(Path("bench/fuzz/r6/strong.json"))
measure(Path(".audit/r6-residuals/shard-000000"),cases,"product6")
PY
```

团队目录中的 `r6/evidence.zip` 保留全部原始帧和设置。包内有逐文件校验值。解压至空的 `.audit/rnd6`，并将第二轮归档解压至 `.audit/rnd2` 后执行“只读回放”。R6 包 SHA-256 为 `e470d22ce9434ca916a315bf755b2425037beeecd8aef83fd3bfc5a9664a8e64`。
