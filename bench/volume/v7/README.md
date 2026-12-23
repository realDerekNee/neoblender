# 体积第七轮复现

> 本轮脚本（`complete.py`、`inspect_stages.py`、`measure.py`、`phone.py`）读取的 `reports/renderer-volume/` 证据不在 `v0.2-dev` 上，留在 `explore/renderer-integrated`。先恢复：`git checkout 9ef956ac -- reports/renderer-volume`（[在线查看](https://github.com/realDerekNee/neoblender/tree/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-volume)）。

从仓库根目录执行。需要本机 Blender 5.3、Metal 光追、渲染库已有的 OIDN 环境，以及装好 NumPy、SciPy 和 Pillow 的 Python。与第五、六轮共用原始 DSL、IR、Cycles EXR 批次与带种子的计时账本。不要用空目录覆盖断点。

```sh
export PYTHONPATH=bench/volume/v7:bench/volume/v6:bench/volume/v5:bench/volume/v4:bench/volume/v3:bench/volume/v2:bench/volume
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NB_VOLUME_EDITION=edition
export NB_RENDER_CORE=1 NB_WAVEFRONT=1 NB_ADAPTIVE=0 NB_DENOISER=quality BENCH_REQUIRE_GPU=1
s=bench/volume/v7
u=target/vol7
out=../../NeoBlender-Volume-R7
mkdir -p "$u" "$out/proof"
```

## 审查

`matrix.py` 从审查线的 6a955c5 读取配对测试，从指定 git 版本单独编译原生程序。默认全档。仅物理档也检查 9 处空间误差，所以 45 项与 6 项全过时总退出码仍可能是 1。先看原表。未生成的原生测试不会从历史结果补齐。

```sh
python bench/volume/v7/matrix.py 7561d54 --physics-only
python bench/volume/v7/save_audit.py 7561d54 "$out/proof/audit" --physics-only
```

## 渲染和打分

每个硬件调用通过 slot.py 申请同一把锁。机器上已有的计时不受影响。运行中要暂停可新建 target/vol7/stop。若它由设备错误或超时产生，先排查设备和日志。仅在确认安全后才可手工恢复。不同渲染版本要用新的目录名，已有的冻结文件不会覆盖。

```sh
python "$s/complete.py"
python "$s/build.py" tiers
python "$s/regression.py" tiers metal normal
python "$s/roll.py" freeze tiers phone,4096,80 stage,112,0 perfume,1792,144
python "$s/roll.py" first tiers perfume phone stage
python "$s/new_refs.py" 0
python "$s/review.py" write "$out" tiers 1
python "$s/review.py" verify "$out" tiers 1
python "$s/roll.py" all tiers perfume phone stage
python "$s/ladder.py" probe 16,100 32,100 64,100 128,100
python "$s/extend.py" phone
python "$s/coverage.py" phone tiers 16,100 32,100 64,100 128,100 256,100 512,100 1024,100 512,50 1024,50 1024,25
python "$s/coverage.py" stage tiers 16,100 32,100 64,100 128,100 256,100
python "$s/coverage.py" perfume tiers 16,100 32,100 64,100 128,100 256,100
python "$s/speed.py" tiers "$out/proof" --halves
python "$s/details.py" tiers "$out/proof"
python "$s/plates.py" tiers "$out"
```

以上为完整流程，已测范围看当轮报告。自适应参数为上限和阈值乘以 10000。每次只启动一个档位搜索。表中只收集同时具备原生图、实用档及独立参考的项目。合成的 2048 参考只用于验质。匿名组使用独立相机时间，禁止用于调参、打分或速度选档。受时间限制时，另一个空目录可用 `--available` 导出全部已完成配对并记录覆盖，需注明未完成的场景。

## 定位

- `probe.py` 和 `inspect_stages.py` 记录原始采样、引导和去噪输出。旧版环节对照要用第六轮内核加只读输出探针。生产计时关闭探针。
- `windows.py` 重放第六轮 4 × 512 的未降噪窗口，`deep.py` 留作独立种子复查。`linear.py` 用 Cycles 对位窗口核实线性量，分层 EXR 按子图分别读取。裁剪实验不用于提速结论。
- `trial.py` 用于开发小组，`roll.py` 冻结后才允许生成盲测样片。匿名文件与开发帧分目录，批量调用的进程时间不可直接分摊到某一张。

## 物理 R6 移植后

渲染版本 f47e883。测试调整 b4bb5e9 的 volume_frames 已和此版本逐字节核验。前面的 tiers 只用于移植之前的对照与匿名包。不要把新版本写到已有 tiers 或旧的 Cycles 目录里。复现时用对应源码构建并冻结，保留 .nb、IR、账本和程序摘要。执行渲染时允许有测试以外的本地文件改动，但程序与冻结的文件摘要必须相同。

```sh
python "$s/matrix_r6.py" f47e883
python "$s/export_r6.py" "$out/proof/audit-r6"
python "$s/build.py" port6
python "$s/roll.py" freeze port6 phone,4096,80 stage,112,0 perfume,1792,144
# 产品档改动后香水三帧合跑超过本线时限。不要重放该批。
python "$s/build.py" supported
python "$s/roll.py" freeze supported phone,4096,80 stage,112,0 perfume,1792,144
python "$s/trial.py" supported take perfume,1792,144,1,31
NB_VOLUME_PROFILE=r6 python "$s/product.py" probe perfume,31,128,100 phone,31,1536,100 stage,31,128,100
NB_VOLUME_PROFILE=r6 python "$s/product.py" ref phone,31 stage,31 perfume,31
NB_VOLUME_PROFILE=r6 NB_VOLUME_BUILD=supported python "$s/product.py" report "$out/proof/r6-product"
```

审查脚本固定 8f882a9，物理档可复用设置、输入、脚本和内容都核对过的 Cycles 端。产品和控制会重新生成。每个原生档都从对应提交重新编译出的探针执行。简版 `--physics-only` 只给物理 45 项、小灯 6 项和配对检查，额外的空间误差看 summary.csv。

测试修订版单独构建。在 b4bb5e9 的源码上执行 `python "$s/build.py" presets`，用 `cmp "$u/port6/volume_frames" "$u/presets/volume_frames"` 校验，再用 `python "$s/regression.py" presets normal metal capped` 分开跑。四个纯数值测试的过滤串为 `pathtracer::volume::tests::forward_`。依次用默认、NB_CLAMP_INDIRECT=1、NB_LEGACY_TRANSPORT=1、NB_PHYSICS_REFERENCE=1、NB_PHYSICS_UNCLAMPED=1 在不同进程执行。

## 移植后的复核

supported 在产品光路不变的条件下，为未钳制的亮点增加相邻样本证据。单独记录 supported 的新预算和运行数据，切勿使用超时进程写出的 PNG 计时。每个香水批次仅一张。practical-200 右列是自适应加 OIDN 的出图，只能检查可见差异。

- `product_common.py "$out/proof/audit-r6"` 提取已验证的产品通用项和小灯，配对的 Cornell 未到齐时只列 41 项。
- `peaks.py "$out/proof"` 对移植前的开发帧做局部峰值一对一匹配。`window_display.py "$out/proof/diagnosis"` 用 Blender 自带的 Python 将 glass/windows 中同一组固定样本的两类线性结果分别平均后做 AgX 变换。
- `transfer.py "$out"` 从已完成的 supported 账本抽取开发帧，展示默认光路改变和降低误触发后的共同效果。
