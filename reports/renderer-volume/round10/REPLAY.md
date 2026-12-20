# 第十轮复核

## 在交付包内独立查图

在本机交付目录运行下列命令。只读 117 张原生 PNG、匿名图和两份证据文件，依赖 NumPy、SciPy、Pillow。无需 Blender、Metal、旧轮次目录或网络。请先完成盲看，复核程序会读左右顺序。

```sh
python3 check_pixels.py
```

它核验文件 SHA-256，重新计算整帧整数平方和、原窗、当前最差窗及 1,705 个同位置窗口的胜出数，核对瓶身、竖线和烟带的指定指标。最后从原生裁片和答案重建匿名图，逐像素比较。历史最差窗的坐标来自第九轮，包内只核算这个位置的误差。要重新定位原窗，需要第九轮文件。

## 仓库里的数值复核

从仓库根目录执行，无需历史图像、GPU 或额外 Python 包。请保留 Python 断言。

```sh
python3 bench/volume/v10/verify10.py reports/renderer-volume/round10/proof
```

这个程序复核 13 帧整组的版本一致性、计时分项、两半参考下限和峰位、R8 的两套 45 项与小灯、成对钳制数据、瓶身分解与配对标准误及匿名图指纹。它用账本计算，不能代替上面的原图检查。

## 在 Studio 上重新渲染

本轮沿用第九轮的 39 组参考、场景源码、.blend、两半参考、Cycles 通过档和第九轮计时后接全 R7 的样片。输入准备见仓库 `reports/renderer-volume/round9/REPLAY.md`。本机原始资产在本分支的 `target/vol2` 至 `target/vol9`，未推入 Git。需要本机 Blender 5.3、原构建工具、离线 Cargo 缓存、Python 环境和共享队列。以下脚本在干净的结果目录执行，构建名称和计时名称不可复用来覆盖旧结果。每个进程去 FIFO 队尾等候，持有独占锁才运行。可用内存低于 55% 时不启动，运行时至少保留 50%，单进程保护上限 55 秒。释放后才冷却。排队和冷却用时不进入速度表。

```sh
v=bench/volume
w=$v/v10
z=target/vol10
py=../.nb-vol/py/bin/python
export PYTHONPATH=$w:$v/v9:$v/v8:$v/v7:$v/v6:$v/v5:$v/v4:$v/v3:$v/v2:$v
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4
export NB_RENDER_CORE=1 NB_WAVEFRONT=1 NB_ADAPTIVE=0 NB_DENOISER=quality
export NB_MIN_FREE_PERCENT=50 NB_BENCH_STOP_ON_RESET=1 NB_BENCH_TIMEOUT_S=55 BENCH_REQUIRE_GPU=1
mkdir -p "$z"
run_volume_r10() {
    "$py" -u "$@" &
    local job=$!
    while kill -0 "$job" 2>/dev/null
    do
        sleep 3
    done
    wait "$job"
}
```

只换内核源码时，保留本轮脚本和数据路径。先在对应历史提交的独立副本中运行 `"$py" "$w/build10.py" 构建名`，再将指定构建目录放进测量工作区的 `target/vol10`。按 `proof/builds.json` 中的完整版本号校验源码和可执行文件。构建分配为 base 对应 02d49d0、line 对应 34d49cb、fan 对应 6d90016、clear 对应 752014b。构建使用两个工作线程。审查对照脚本还需要本地可解析的审查提交 b1ff966b73。

```sh
run_volume_r10 "$w/check10.py" base settings furnace normal metal
run_volume_r10 "$w/matrix10.py" 02d49d0
run_volume_r10 "$w/clamp10.py"
run_volume_r10 "$w/swap10.py"
"$py" "$w/loss10.py"
"$py" "$w/metric10.py" r9
"$py" "$w/assess10.py" cycles
run_volume_r10 "$w/film10.py" base r8port,phone,1024,16,4,60,16,11,6 r8port,stage,64,8,4,60,1,6,36 r8port,perfume,1536,80,4,56,31,6,36
run_volume_r10 "$w/queue10.py" line select,perfume,1792,80,4,56,6,31,36 select,perfume,1792,80,3
run_volume_r10 "$w/queue10.py" line select,stage,96,24,4,60,1,6,36
run_volume_r10 "$w/queue10.py" fan mist,stage,96,20,7,60,6,1,36,56,31,16
run_volume_r10 "$w/queue10.py" fan thick,perfume,2048,160,3,6,31,36
run_volume_r10 "$w/queue10.py" clear rim24,phone,4096,24,7,16,60,11,1,6,31,36 rim24,phone,4096,24,6
run_volume_r10 "$w/queue10.py" clear veil,stage,80,24,7,60,1,6,11,31,36,56 veil,stage,80,24,6
run_volume_r10 "$w/check10.py" clear normal metal
"$py" "$w/assess10.py" r8port mist thick select rim24 veil
"$py" -m unittest test_gate10 test_fifo10 test_gate9
```

取样频率试验和线性分解只用于诊断。所有渲染仍在共享锁内进行。小窗保留原摄影机坐标，缺少窗外信息，分数不替代计时的 1080p 整帧。香水是盒子边界，clear 的预编译库固定为 16。另从带有 matches_embedded_pilots 的本轮最终源码构建 cadence，只有带重编译证据的 4 和 64 才可纳入比较。

```sh
run_volume_r10 "$w/probe10.py" base glass,perfume,1536,80,56,31,1,36
"$py" "$w/raw10.py"
run_volume_r10 "$w/body10.py" line cycles
run_volume_r10 "$w/paired10.py" cpu cycles
"$py" "$w/paired10.py" score
"$py" "$w/paths10.py"
run_volume_r10 "$w/shaft10.py"
run_volume_r10 "$w/guide10.py" clear 16
run_volume_r10 "$w/guide10.py" cadence 4 64
"$py" "$w/coherence10.py" 64 16 4
```

准备新的交付目录，把本次核对的审查表和成对钳制证据分别放在其 `proof/r8` 与 `proof/clamp` 下。下列导出只对完整方案排名，缺帧或任意一帧未过就不给该档倍数。匿名图只抽一次，程序拒绝覆写已有答案。离线预检可用 `--tabulate-only`，不抽左右顺序。

```sh
out=$z/delivery
mkdir -p "$out/proof"
cp -R reports/renderer-volume/round10/proof/r8 reports/renderer-volume/round10/proof/clamp "$out/proof/"
"$py" "$w/export10.py" "$out" base=02d49d0 line=34d49cb fan=6d90016 clear=752014b -- r8port mist thick select rim24 veil
"$py" "$w/compare10.py" "$out"
"$py" "$w/bias10.py" "$out"
cp "$z/escape/means.csv" "$out/proof/bottle-clamp.csv"
cp "$z/escape/paired.csv" "$out/proof/bottle-seeds.csv"
"$py" "$w/verify10.py" "$out/proof" --images
"$py" "$w/check_pixels.py" "$out"
```
