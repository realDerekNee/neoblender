# 第三轮复现说明

在 `explore/fuzz-vs-cycles` 的仓库根目录执行。需要本机的 Blender 5、Python 3.11+、NumPy、Pillow、Rust、Xcode 和 macOS 的 `shlock`。所有大批量渲染共用 `/Users/dereknee/Documents/flowith-space/.gpu-bench.lock`，不要再手动套同一把锁。独立批次退出时立即释放，等至少 30 秒再取锁。计算分数、压缩、编译不持锁。构建探针需要共用临时源码目录，请逐个构建。以下命令分别说明各项工作，使用新的输出目录可避免覆盖证据。

## 最小验证

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER="$(xcrun -f clang)"
python3 bench/fuzz/probe.py shortgap b4cc224 --sss
python3 bench/fuzz/probe.py guarded bba31bc --sss
for ext in '' .sha .sss
do
  ln ".audit/guarded$ext" ".audit/match$ext"
done
python3 bench/fuzz/diagonal.py .audit/check-diagonal shortgap guarded
python3 bench/fuzz/confirm3.py .audit/demo/confirm shortgap guarded match --out .audit/demo-results
```

最简长焦测试使用 [两帧配方](regressions/diagonal.json) 的前两项。同一进程先渲染 `a0_build`，再渲染 `a1_rotate`，每帧两种子。后两项保留粗玻璃和黑挡板。CPU 及修复版应满足黑平面每个通道精确为零，玻璃没有纯白像素。黑平面是明确的绝对值断言，不加入随机对拍的相对误差统计。实际旧版是否复现还受设备和驱动影响。

`confirm3.py` 额外运行材质目标、同一新二进制在两种 BSDF 模式下的消融，以及产品和无钳位对照。在原第二轮数据目录可用时附加 `--r2 .audit/rnd2` 会导入两个角度组的 Cycles 参考及旧版结果。加 `--check` 从已有线性 RGB 重新评分。原始运行的 `guarded` 为隔离构建 `aaa926d`，与正式提交 `bba31bc` 的整个 `crates` 树相同。 `match` 与 `guarded` 是同一可执行文件的两个名字。

## 主筛与产品档

```sh
python3 bench/fuzz/paired.py .audit/demo/screen --studio --sss --probes guarded --count 12000 --seed 20261220 --width 16 --spp 64 --batch 160
python3 bench/fuzz/probe.py release5 db65051 --sss
python3 bench/fuzz/product.py .audit/rnd2/open .audit/demo/product release5
```

- 新的 16×16、64 spp 主筛自动运行第二阶段。低采样通过者保留原判，失败者仅用 1,024 spp 结果裁决，双黑且只有太阳的均匀世界雾增加一次体积反弹。结果在 `adjudicated/<探针>/physics.csv`。加 `--cycles-bsdf` 可在参考积分设置下比较 Cycles 的方向性材质，两阶段使用相同开关。加 `--screen-only` 可仅执行第一阶段。
- 若仅复验旧批次，执行 `python3 bench/fuzz/resample.py .audit/rnd2/open .audit/demo/rejudge --probe shortgap --volume-probe optics`。需事先构建支持体积开关的 `optics` 探针，使用提交 `c25331c` 和 `--sss`。本轮将全部双黑组合并到 `fog3.py`，其余保留原 `shortgap` 探针，避免把场景重选和渲染器版本变化混为同一口径。
- 复验所有双黑及额外照明对照，执行 `python3 bench/fuzz/fog3.py .audit/rnd2 .audit/demo/fog optics`。仅 `sun` 保留原照明。额外 `local` 和 `zero` 两组用有限面灯检查反弹开关是否产生可测效果。
- `product.py` 按场景号排序后以种子 73911 无放回抽取 1,000 景。它需要旧版 `shortgap` 以核对母集。产品光路默认设置与无钳位设置分开启动，两种渲染器各执行两组，并在所有未通过案例上重复。降噪和自适应采样在统一验收中关闭。结果只代表渲染器线性输出。
- `ports3.py .audit/demo/ports optics` 复用物理线输入，每种子 16,384 spp。两组都重新跑 Cycles 和两个 Neo 探针。采用原验收脚本给这两个场景的 5% 能量阈值、6% 空间阈值。

## 从存档复核

把第二轮与第三轮的证据包分别解压到 `.audit/rnd2` 和 `.audit/rnd3` 的空目录。下列复核无需重渲染。完整结果需要所有分片。在途分片不计入正式总数。

```sh
python3 bench/fuzz/review3.py .audit/rnd2 .audit/rnd3 .audit/results3 --verify --volume optics --product release5
python3 bench/fuzz/support3.py .audit/rnd3 .audit/rnd2 .audit/results3
python3 bench/fuzz/confirm3.py .audit/rnd3/confirm shortgap guarded match --check --out .audit/results3
python3 bench/fuzz/figures3.py .audit/rnd3 .audit/results3
python3 bench/fuzz/test_round3.py
python3 bench/fuzz/test_fuzz.py
```

复核时会检查输入集合、每个运动子帧、两种子、样本数、两侧设置、二进制是否混用、原始分数是否漂移，以及是否漏掉失败或擅自复采通过项。光照诊断和后续修复的定向验证独立列示。旧批次与新批次的通过数分别保存，不能直接相加。

## 隔离诊断

[诊断构建包](diagnostics.bundle) 保留四个只用于验证的提交，移植时取 [PORTS.md](PORTS.md) 列出的提交即可。用 `git bundle verify` 和 `git bundle unbundle` 读入对象，再通过 `probe.py` 指定提交。 `d085794` 是只改方向性材质的消融，基于 `9b18914`。 `1f850f5` 是基于 `c25331c` 的加速结构开关探针，改动见 [探针差异](refit.trace.patch)。 `aaa926d` 与 `bba31bc` 的渲染代码一致。

[加速结构对照表](acceleration.csv) 的八种配置各启一次进程。使用存档中的 `asprobe/plan.json` 作为同一个输入，清除外部 NB/HB 渲染变量，按表的 FUZZ_AS 和三个 NB 列设置。诊断程序参数依次为输入文件、空输出目录和 `metal`。测量仍须用统一锁。被动复算可执行 `python3 bench/fuzz/support3.py .audit/rnd3 .audit/rnd2 .audit/results3 --only acceleration`。跟踪变量只存在于探针，正式渲染器没有这些开关。

## 产品档单位修复

`scaled` 由隔离构建 `9d0b868` 生成，渲染代码与 `ca6e3897` 完全相同。原产品档采样数据保存在 `product` 下。单位修复使用同一批次的 Cycles 和无钳位参考。若使用新的测量目录，先运行上面的 `product.py`，确保其结果保存到 `.audit/demo/product`。

```sh
python3 bench/fuzz/probe.py scaled ca6e3897 --sss
python3 bench/fuzz/scale3.py .audit/demo release5 scaled --out .audit/demo-results
python3 bench/fuzz/postscale3.py .audit/demo .audit/demo-results
```

从第三轮存档复核时将 `.audit/demo` 换为 `.audit/rnd3`，对两个测量命令附加 `--check`。筛查和复验各自针对修复前后的失败集裁决。修前复采而修后初筛已过的样本不再用高采样替换。修后新增的初筛失败会单独生成高采样输入。

主筛尚未跑完时，`review3.py` 增加 `--prefix --verify` 并去掉 `--product`，可只复核连续且完整的千景段。输出名称带 `-prefix`，有一个缺失项即截断，不能覆盖全量结果。产品档独立复核可在 `postscale3.py` 命令后增加 `--source .audit/rnd2`，核实抽样顺序和母集。

## 随机场景中的材质对照

在首批连续 4,000 景的复判结果中固定全部 69 个明显偏差。以同一物理预算、同一份可执行文件分别启用互易和方向性材质，并逐帧比较重新跑出的 Cycles 与原复判的线性 RGB。此处按原失败选样，结果不能并入总体通过率。

```sh
for ext in '' .sha .sss
do
  ln ".audit/scaled$ext" ".audit/directional$ext"
done
python3 bench/fuzz/transfer3.py .audit/rnd3 .audit/results3
```

以上命令用于有完整复判数据、尚无 `transfer/` 的目录。已有存档时只需执行最后一行并附加 `--check`，无需构建程序或重新链接。输出为 `transfer.csv`。其中 `original` 是第二轮基线，后两列判定来自相同的第三轮构建，仅材质开关不同。
