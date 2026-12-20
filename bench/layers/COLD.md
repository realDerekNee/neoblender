# 四层冷启动和同时间验收

Sprite Fright 的 Blender 3.0 示例使用帧 155、960 × 480，原始启用层依次为 Background、Foreground、Fog_foreground、Fog_background。环境依赖见 [README](README.md) 和 [双种子协议](PAIRED.md)。请保留两个独立的 Cycles 512 spp 参考和上一版两个 16 spp 的原生输出。下面的命令从仓库根目录执行，使用新的输出目录。所有计时在本机完成。

## 时间范围

默认一张完整的冷帧占一次队列位置。可选的 A/B 配对模式为同一种子排一次队。进队和等待不计时，取得共享锁后才启动计时。计时从启动新 Blender 进程前开始，包含打开原工程、检查合成图、求值、渲染所有图层、合成、存盘和收尾。Neo 使用独立的 Metal 渲染器和 Python 合成器，Blender 负责读取和求值。Cycles 使用 Blender 的原合成图。两者都禁用自适应、降噪和动态种子，输出线性浮点。保留原项目的光路和色彩管理。互不读取对方的结果。冷启动指新进程、从原始工程开始，无跨帧导出缓存，保留操作系统文件缓存和驱动缓存。

`--compact` 让一个后台线程校验和压缩已完成的原生中间文件，也计入总时长。普通层通过私有管道把渲染器的输出边写边压缩并核对 SHA-256。需要读取原始缓冲的阴影捕捉层在多次渲染完成后再异步归档。压缩网格与实例分别使用 256 MiB 以内的内存暂存，超过上限才转入工作树下的临时文件。位移处理前后的两份网格不需要同时落盘。普通层在压缩模式下各自通过私有管道读取同一份压缩网格，每次从头开始。需要重复读取的阴影捕捉批次保留可寻址文件。每层计时包含原生渲染进程启动、场景解码、准备、上传、加速结构、追踪、读回及存盘。`cold-times.csv` 的 `capture` 与 `trace_save` 按层求和，再加 `assembly` 和 `other` 等于 `cold`。`prepared_scene` 含 `decode_scene`，`base_AS` 和 `instance_AS` 分别属于 `upload` 和 `gpu_render`，子项不能再加到父项上。每次释放锁后本工作树至少等 31 秒才再排队。无需手动套锁。

## 冷帧

```sh
export BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
export NB_BENCH_LOCK=/Users/dereknee/Documents/flowith-space/.gpu-bench.lock
cargo build --release -j2 -p neoblender-render --example production
sh bench/first_frame/build_mesh.sh
src=../render-layers-cache/sprite30/Blender-3.0.blend
r=target/cold
old=target/r2
for seed in 42 83
do
    python3 bench/layers/cold.py "$src" "$r/neo-$seed" --seed "$seed" --height 480 --spp 16 --compact --share-holdouts --bulk-mesh --parallel-charts || exit 1
done
python3 bench/layers/cold_times.py "$r/cold-times.csv" "$r/neo-42" "$r/neo-83"
```

如需把两个引擎的计时尽量排在相近机器负载下，在启动上述冷帧前准备同级文件 `$r/neo-42.pair.json`，种子 83 同理。文件必须包含以秒为单位的固定开销和每样本开销。可以指定布尔值 `bulk_mesh` 和 `parallel_charts` 覆盖导出开关。示例如下。

```json
{"estimated_setup": 242.0, "estimated_per_spp": 0.6925875030241935}
```

配对模式在计时前读取此计划。Neo 完整冷帧结束时，按实测秒数减预估固定开销、除以预估单样本秒数，取最接近的整数并限制到 1 至 512。若 Neo 用时不超过 300 秒，立刻在同一个队列时段内启动独立的 Cycles 冷进程。两个引擎之间不传场景数据、几何或图像，不做评分。Cycles 完成后立即释放锁。若 Neo 超过 300 秒，直接放锁，并记录 `plan.json` 中的 `deferred`，再单独排 Cycles。对于已配对的种子，跳过下方单独渲染 Cycles 的命令。实际验收只使用独立的开始结束时间。

默认只共享同帧、成员一致且满足约束的层。可用 `--isolated` 强制独立求值。`--share-holdouts` 额外检查纯遮罩或间接光子集。保留实例源范围、验证可见性、按层重新生成体积和灯数据。不能证明兼容的子集走单独捕获。检查 `capture.log` 的 `NB_LAYER_BATCH` 和 `cold.json` 的 `batch`。复用仅限当前帧的静态输入。每层有独立的渲染和合成输入，绝不复用像素。

用已完成的高低档 Cycles 日志先估计下一次样本数。提供上一次完整冷帧目录作为最后一个参数时，采用最近一次完整启动的耗时估计固定开销。估计式只决定下一次试跑设置，无法生成分数。

```sh
python3 bench/layers/cycles_budget.py "$r/neo-42" "$old/ref-a" "$old/ref-b" "$old/low-a" "$old/low-b"
# 先设置实测候选的整数 SPP42，下一次可把 cycles-42 追加到校准日志末尾
python3 bench/layers/cold.py "$src" "$r/cycles-42" --cycles --seed 42 --spp "${SPP42:?}"
python3 bench/layers/cycles_budget.py "$r/neo-83" "$old/ref-a" "$old/ref-b" "$old/low-a" "$old/low-b" "$r/cycles-42"
python3 bench/layers/cold.py "$src" "$r/cycles-83" --cycles --seed 83 --spp "${SPP83:?}"
```

同时间判定采用预设容差。两个种子都须满足 `abs(Cycles 冷帧秒数 / Neo 冷帧秒数 − 1) ≤ 0.05`。有多个候选时只按时长选最接近的一次，保留其他实测时间。若整帧时间超出容差，仍记录误差，`equal_time_pass` 保持为假。无插值出图、按噪声换算样本或截去准备时间。

## 首帧线接入

从 `explore/first-frame@5258a25b` 取对应源码。保留原版 `build_mesh.sh`、`bulk_mesh.c`、`blender_host.py` 和 `chart_stream.py`。原 `bulk_mesh.py` 的 Batch 增加匿名 mmap 输出选项。测试选取原 `test_new_scene.py` 的材质 ID、数组边界、异常索引与实例变换检查。导出器与源分支的冷帧定义不同，这里仍从新进程开始计时，辅助进程的启动、打开场景和关闭均计入。

* `--bulk-mesh` 使用原生批处理器展开求值后的网格，保留顶点、角点、材质槽与变换的顺序。在原实现验证过的 5.3 小端布局才允许直接借用 RNA。5.2 按数组用 `foreach_get` 复制。临时转网格、显式位移走原路径。这个模块限定 600 万个基底三角形，更大的工程去掉该开关。重复实例由当前线的 TLAS 沿用变换表，批处理只展开基底与独立网格。
* `--parallel-charts` 用两个独立的首帧 UV worker，按原清单烘焙无光照材质输入。主进程负责环境。静态无外链的首帧可仅加载本地材质。链接库、非首帧、动画或天空卡片改用完整工程，避免同名错配。场景纹理限制不兼容时用串行模式。若清单变化或 worker 失败，记录原因后回到串行路径。检查 `scene.json` 的 `bulk_profile` 和 `chart_profile`，后者包含 `mode`、页数及每个进程的 CPU 处理时间。并行子任务不得再次加进总时长。
* 比对时保留两次启动的实际开关。若两个种子用了不同导出路径，需核对材质和几何清单，分开报告计时。跨设置的残差内积仅作诊断。

```sh
python3 -m unittest discover -s bench/first_frame -p test_layer_port.py
env -u PYTHONPATH "$BLENDER" -b --factory-startup -Y -t 2 --python-exit-code 2 -P bench/layers/check_layer_charts.py -- target/check-layer-charts
```

## 对照

```sh
config=/Applications/Blender.app/Contents/Resources/5.2/datafiles/colormanagement/config.ocio
set -- --high "$old/ref-a" "$old/ref-b" --low "$r/cycles-42" "$r/cycles-83" --neo "$r/neo-42" "$r/neo-83"
python3 bench/layers/quality.py "$r/score" "$@" --wall --legacy-source "$src"
python3 bench/layers/proof.py "$r/score" "$config" "$@"
python3 bench/layers/material_scores.py "$r/score/materials.csv" "$@"
set -- "$@" --previous "$old/ready/neo-42" "$old/ready/neo-83"
python3 bench/layers/closeups.py "$r/score" "$config" "$@"
python3 bench/layers/data_passes.py "$r/score/data-passes.csv" "$@"
for seed in 42 83
do
    env -u PYTHONPATH "$BLENDER" -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/layers/readback.py -- "$r/cycles-$seed" "$r/neo-$seed/neo.exr" "$r/score/readback-$seed.json" || exit 1
done
```

质量门槛同时要求两次单图对两张独立高样本参考的四种误差差值均不为正、单帧噪声不高于 Cycles、系统偏差不高于 Cycles。后两项由独立种子的差值与残差内积估计，详见 [双种子协议](PAIRED.md)。保留带符号的平方偏差估计，负值只在开方显示时截到零。高动态范围异常值全部保留。图像展示使用同一份 Filmic 变换，放大和双种子平均仅用于诊断。

脸部矩形在前景层取左上原点的 x=[324,486)、y=[155,305)，最终合成按 Flip X 对位。固定材质遮罩取上一版两个种子都归于同一材质的像素。通道对照只看原工程开启的项目。深度把前后景分错和重叠区 Z 距离分开，法线把缺失、分量误差和重叠区夹角分开。Cryptomatte 分别对位检查 ID 位模式、权重和按 ID 实际提取的覆盖率 L1，最后一项允许排名互换。

## R6 产品档复测

普通导入保留工程光路。工程显式设置非零钳制时，主动开启 R6 场景钳制。单独指定 `--r6-product` 会在 Neo 计时进程内对每层应用不钳制、不做光泽过滤、光泽上限 8。保留总反弹数、漫反射和透射上限、AO、像素过滤器。原工程从不改写。时钟保留 `capture.project_limits` 和 `capture.effective_limits`。原场景最大反弹数为 4，配置光泽上限 8 不代表每条光路都能走满 8 次。Cycles 两份参考和同时间对照均保留原工程光路，用来评估产品配置与工程目标的差异。

种子 83 有已归档的 R5 结果。下例选择独立输出目录测同一个种子。计划值用上一组实际 Cycles 记录标定，只影响采样数。比较器拒绝缺少产品档记录、参考设置不一致、重复参考种子或图层记录不一致的输出。计时结束和放锁之后才读参考。

```sh
r=target/r3
out="$r/new-product"
mkdir -p "$out"
printf '%s\n' '{"estimated_setup":196.79006650973753,"estimated_per_spp":0.6925875030241935,"bulk_mesh":true,"parallel_charts":true}' > "$out/neo-83.pair.json"
python3 bench/layers/cold.py "$src" "$out/neo-83" --seed 83 --spp 16 --compact --share-holdouts --r6-product
python3 bench/layers/matched_frame.py "$out/score" "$config" "$src" "$r/r5/neo-83" "$out/neo-83" "$out/cycles-83" --high "$old/ref-a" "$old/ref-b" --previous "$old/ready/neo-42" "$old/ready/neo-83"
python3 bench/layers/cold_times.py "$out/score/cold-times.csv" "$r/r5/neo-83" "$out/neo-83"
env -u PYTHONPATH "$BLENDER" -b --factory-startup -Y -t 3 --python-exit-code 2 -P bench/layers/readback.py -- "$out/cycles-83" "$out/neo-83/neo.exr" "$out/score/readback-83.json"
```

若计划中 `deferred` 为真，须先另行运行上文的 Cycles 命令，再执行评分。只有实际用时相差不超过 5% 的结果才进入同时间讨论。单个种子只报告逐帧误差、通道、带符号能量差和显示差。4 × 4 与 8 × 8 的线性均值只作低频诊断。独立双种子的噪声与系统偏差仍用上面的完整协议。
