# 第六轮复核 · 体积光和雾

> 下面命令读取的 `reports/renderer-volume/` 证据不在 `v0.2-dev` 上，留在 `explore/renderer-integrated`。先恢复：`git checkout 9ef956ac -- reports/renderer-volume`（[在线查看](https://github.com/realDerekNee/neoblender/tree/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-volume)）。

[预先约定](PROTOCOL.md) · [移植说明](port/README.md) · [报告和数据](https://github.com/realDerekNee/neoblender/blob/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-volume/round6/REPORT.md)

## 不需要 GPU 的复算

在仓库根目录用 Python 3。第一条命令只用标准库，从原始批次复算 39 帧各自的 1024、2048 spp 成本，再验冻结版与修复版的双向分数判定、汇总、采样预算和进程时长。单独执行第二条运行共享锁和内存监控的模拟测试。

```sh
python3 bench/volume/v6/verify_six.py reports/renderer-volume/round6/proof
python3 bench/core/test_quiet.py -v
```

匿名对照请先用交付目录里的 `Anonymous-200.zip` 或 `Review-39.zip`。二者同序，答案表独立。填空表时第二列写判为 Cycles 的 A 或 B，保存为独立文件。原分辨率和放大图均以 100% 显示，避免再缩放。每个镜头固定同一位置，拍摄物会移动。模型自测使用另一套随机表。

有标签的 `Replay-39.zip` 另含三支片的 39 对源脚本、156 张无损图、原始局部线性样本、噪声样本和复核程序。解压到一个新目录，安装 NumPy、SciPy 和 Pillow，运行 `python3 check_capture.py`。也可在仓库内重新计算，使用下方的 PYTHONPATH 后执行 `python3 "$v/check_capture.py" "$out/Replay-39.zip"`。它复核 195 次全幅比较，每帧对整组一次、两个方向各两次。原生加 Cycles 的两个 1024 spp 方向各用目标自己的局部方差掩模。时间从记录复算，无法由图片重建。玻璃测量按原 84×84 线性窗口复算 3 档均值和合并标准误。折面的原始种子图保留 8 像素外圈，超过滤波半径。脚本不做回归拟合，勿用 Python 的 -O 模式。

## 用实验机归档重建

根目录运行。完整重渲要有[第五轮归档](../v5/README.md)中的 `target/vol2/hero`、`target/vol4/film`、`target/vol5`，其中包含逐种子线性文件、已验证的原始输入、成片和末段光路。它们不在 Git 中。Mac Metal、Blender 5.3、OIDN Metal，Python 3.13 与上述依赖。封存的第六轮内核是 `50344c1`。原生和参考文件写在不同目录，每个版本只用一个独立编译目录。对照二进制和产品二进制不能共用构建缓存。

```sh
v=bench/volume/v6
t=target/vol6
out="$t/delivery"
proof="$out/proof"
bp=/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13
export PYTHONPATH="$v:bench/volume/v5:bench/volume/v4:bench/volume/v3:bench/volume/v2:bench/volume"
export NB_VOLUME_EDITION=edition RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export NB_MIN_FREE_PERCENT=50 NB_BENCH_STOP_ON_RESET=1
mkdir -p "$proof"
cp reports/renderer-volume/round5/proof/checkpoint-batches.csv "$proof/prior-batches.csv"
python3 -u "$v/resume.py"
python3 -u "$v/run.py" final build volume study fold extra rose_feet crescent fused replay fog fused-fog wall phone stage perfume suite physics source kite lantern
```

`resume.py` 按已提交的种子数续跑，只向有效记录尾部追加。可在 `target/vol6` 放置 `stop-refs` 文件，当前短批结束后正常让出。完整批次不会重渲。新拍的 `run.py` 首次命令要求空的 final 目录，已有同版二进制时省略 build。共享队列用同一把锁。空闲内存查询失败时不会启动渲染。紧急停止只作用于本线的子进程。CPU 诊断在独立源码副本中注入临时探针，产品不带探针。

```sh
python3 "$v/experiment.py" build
python3 "$v/experiment.py" diag 1024 0,1,2,3,4,5,8,9,16,17 rose_feet,1320,852
python3 "$v/experiment.py" deep 6144 1,3 'rose_feet,1320,852;rose_feet,1308,864'
python3 "$v/first_half.py" "$proof" R5 final
python3 "$v/cohort.py" "$proof" R5 final
python3 "$v/verify_six.py" "$proof"
python3 "$v/measure.py" "$proof" picked channel coherent final
python3 "$v/locator.py" "$proof" final
python3 "$v/texture.py" "$proof" final
python3 "$v/detail.py" "$proof" final
"$bp" "$v/tiles.py" "$proof" final
python3 "$v/views.py" "$proof" final
cp "$t/final/inputs.csv" "$t/final/events.csv" "$t/final/routes.csv" "$proof/"
python3 "$v/replay_pack.py" "$out" samples pack
```

`picked` 为移植后带雾中光源补丁的对照，`channel` 为 `11b9d02`，`coherent` 为 `de8753f`，`final` 为 `50344c1`。测量脚本只列存在的中间实验。只需对最终版复核可用 `measure.py "$proof" final`。首次建表用原始文件，后续重复使用已记分的帧时要核对源文件、参考成片、原生成片及分批记录。改采样、脚本或版本时请用新目录。

## 匿名对照的两套顺序

```sh
python3 "$v/blind.py" "$out" final archive verify sheets
python3 "$v/blind.py" "$out" final /path/to/completed-scores.csv
```

第二条在独立答卷已填完后执行。内部自测用 `inspect_pairs.py prepare final`，每张三个局部。按页用 `inspect_pairs.py record 'A/低/理由' 'B/中/理由' 'A/高/理由'` 逐组追加，全部填完才执行 `inspect_pairs.py score "$proof"`。示例选项只说明格式。两套顺序均重新随机，不能互用答案，也不能由自测推断人眼识别率。

## 队列因共用机争用暂停时

`verify_six.py` 只接受 312 批全部有效的完整实验。中途存档使用下面的独立检查，不会把缺少 B 半组的帧算入双向画质、较快半组、2048 或匿名对照。先按上文完成 first_half、cohort 和局部测量。每次新建交付目录，保存第五轮 130 批文件，复制 inputs、events、routes 三表。写断点前确保没有本线在写批次，按下式另做导出。

```sh
python3 "$v/progress.py" "$proof" snapshot
python3 "$v/progress.py" "$proof"
python3 "$v/blind.py" "$out" final --checkpoint archive verify sheets
python3 "$v/replay_pack.py" "$out" samples checkpoint
python3 "$v/check_capture.py" "$out/Replay-checkpoint.zip"
```

`progress.py` 不带 snapshot 时仅需标准库，复验 39 个位置各自已接受的种子、旧批次、时间和完整子集的双向门槛。`index.csv` 中 left 是剩余批数，`all-batches.csv` 包含已接受的全部记录，`batches.csv` 只含完成 2048 spp 的帧。断点复核包仍有全部 39 个位置的原生图和第一半。封存最后一页不足三对的模型自测时，在 prepare 命令末尾加 finish。完成断点后需要另用新目录和新随机顺序，不复用已揭晓的内部试题。
