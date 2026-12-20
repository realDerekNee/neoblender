# 体积第七轮复现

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
