# 第九轮复验

这组实验沿用第八轮的本机数据目录。先按仓库的第八轮说明 `bench/volume/v8/REPLAY.md` 准备场景、原始光路设置、八个独立种子生成的两半参考、原始 2048 参考、旧版构建和时间记录。独立种子对照要保留第八轮的 pilot 测试二进制。脚本按原文件的 SHA-256 校验四个工程，使用 1920 × 1080、AgX 和工程里的光路参数。曝光和光源与生成参考的脚本一致。

从仓库根目录执行。先定义下列变量和 run_volume_batch。用正式内核时跳过 wisp 的构建，直接看下节。历史 wisp 是审查移植前的实现，需用 a995474 的代码单独构建。队列沿用 v7 的进程检查、内存保护、磁盘检查和共享 GPU 锁。每个短进程都独立申请，用完先释放再冷却。遇到其他工作抢占时丢弃本批计时并重做。日志中的退出码 75 或 77 属于这些无效批次。出现其他异常会写入 target/vol9/stop，先查日志和设备状态再决定是否恢复。

```sh
v=bench/volume
t=$v/v9
q=target/vol9
py=../.nb-vol/py/bin/python
export PYTHONPATH=$t:$v/v8:$v/v7:$v/v6:$v/v5:$v/v4:$v/v3:$v/v2:$v
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4
mkdir -p "$q"
"$py" "$t"/run9.py build wisp
"$py" -c 'from pathlib import Path; from session8 import slot; slot.base=Path("target/vol9"); slot.stop=slot.base/"stop"; import regression; regression.run("wisp","normal"); regression.run("wisp","metal")'
```

构建名只用一次。更改内核后需要换名。每组参数也要使用独立结果名，已写入逐帧账本的样本不会再跑。要重计时，请在新结果目录里重跑全部样本。用下面的方式按进程等候，状态查询不占 GPU 锁。

```sh
run_volume_batch() {
    "$py" -u "$@" &
    task=$!
    while kill -0 "$task" 2>/dev/null; do sleep 3; done
    wait "$task"
}
```

## 本轮计时构建，含 R7 前三笔

计时指纹对应 5930565 的渲染库。使用本轮脚本和 5930565 的渲染器、桥接层与示例程序。在独立的复现实验目录中按下面顺序先做计时、再做移植验证，避免把额外对照计入原始样本。先准备第八轮输入和测试构建，安装本机已有的 numpy、scipy、Pillow，保留本仓库的审查提交 08a0e46 和参考资料。在下文三支片一节运行 stock9、capture9 和 search9。前轮数据和 wisp 只用来保留对照与诊断。正式数据用新的标签，仍在共享锁下逐批执行。

```sh
"$py" "$t"/run9.py build formal
run_volume_batch "$t"/formal9.py settings tests
run_volume_batch "$t"/formal9.py filming,stage,64,8,3 mini,phone,1024,16,3
run_volume_batch "$t"/formal9.py glass80,perfume,1792,80,3,6,31,36 glass80,perfume,1792,80,3,56,60,51
run_volume_batch "$t"/formal9.py glass80,perfume,1792,80,3
run_volume_batch "$t"/formal9.py glass1280,perfume,1280,80,3,6,31,36 glass1280,perfume,1280,80,3
run_volume_batch "$t"/formal9.py glass1536,perfume,1536,80,3,6,31,36 glass1536,perfume,1536,80,3
run_volume_batch "$t"/formal9.py seeds sampling="$q"/out
run_volume_batch "$t"/matrix9.py 5930565
"$py" "$t"/proof9.py "$q"/out formal
"$py" "$t"/verify9.py "$q"/out/proof
```

settings 用 Blender 读取四个原工程和每个抽样帧。11 项设置必须与已保存的值逐项相同。正式任务在创建进程前清除旧的光路开关，volume_frames 经 --cycles 读入同一份 JSON，诊断二进制通过 NB_PROBE_CYCLES_JSON 读入。场景文件的哈希、正式构建指纹、逐帧测量和照片哈希分别在 saved.json、build.json、frames.csv 和 accepted.csv。凹月的 control 与开发组由下文 repeat9 生成。正式 24 对结果写入 fresh.csv 和 paired.csv，旧开关复测带 -switches 后缀。

matrix9 在 target/vol9/upstream-r7 中展开固定版本的物理验收工具，用 git 里的指定提交独立构建探针。只调整编译并行度和共享机锁，保持审查场景、评分代码和门槛。验收在本机跑自己的 Cycles 对照。目录可断点续跑。

## 完整 R7 复验

计时结束后，渲染器用 16c9824 构建。使用本线同一个 GPU 锁，保留上述正式试验的图、账本、原来的 54 张 Cycles 物理对照、5930565 的探针与凹月局部输出。薄片边界检查会用到第七轮复验的 f47e883923de CPU 探针，位置为 target/vol7/upstream-r6/.audit/probe-0-f47e883923de 及其同名 .sha 文件。原物理计划使用 08a0e46，专项 volume.py 和 sheet.py 固定在 6f0fa39。无需重建时间基准。

```sh
"$py" "$t"/run9.py build complete-r7
run_volume_batch "$t"/after9.py 16c9824 tests
run_volume_batch "$t"/after9.py 16c9824 matrix boundaries
run_volume_batch "$t"/control9.py
run_volume_batch "$t"/cross9.py
run_volume_batch "$t"/cross9.py --unclamped
run_volume_batch "$t"/after9.py 16c9824 full="$q"/out/proof
run_volume_batch "$t"/after9.py 16c9824 focused
```

focused 在末尾额外要求 75 份文件的 SHA-256 全相等。这个严于画质门槛的检查在本次运行返回 1。保留该失败记录，核实输出完整且无设备异常后，用下列命令把同一版本重复渲染作为对照，检查线性数据、显示图和亮峰匹配的波动。verify_port9 会独立列出文件一致性的实际通过数和失败状态。打包时另存完整 R7 的 39 帧得分 scores.csv。复算时逐帧核对两半参考的门槛、渲染器指纹、参考图和成图哈希、采样档位，并与计时版共用同一份验收函数。

```sh
run_volume_batch "$t"/deltas9.py repeat
"$py" "$t"/padding9.py "$q"/out/proof
"$py" "$t"/verify_port9.py "$q"/out/proof --package
python3 bench/volume/v9/verify_port9.py reports/renderer-volume/round9/proof
```

control9 会从审查线 08a0e46 与 aa0ea62 分别构建探针。审查线的旧版本没有本线 6c4cb4e 引入的三处体积深度保护。初次复验假定本线也会截断散射，该断言失败，已改为要求两个体积版本均与 CPU 相符，并单独在原审查提交复现截断。

cross9 用同一体积用例，保持零表面反弹、三次体积反弹。原种子 233 之外再用 16 个固定独立种子对拍两条线的 CPU 输出。使用每张线性图的算术均值，按配对种子重抽 20000 次计算相对偏差区间。第二次只对专项测试场景显式写入 sample_clamp_indirect=0，脚本会核对两份计划的其余数据全部相同。产品工程及其计时不使用此开关。

后两笔只改变不透明波前的体积步数上限和严格 CPU 档的薄片截止条件。主场景回归按计时表冻结的获选参数执行，在三支片上逐帧检查原门槛，记录 RGB 像素差异。R7 复验数据与原计时独立存放。本轮 13 帧速度用 5930565 的记录，下一轮以 16c9824 的渲染器为起点。

## 三支片

[共同验收](PROTOCOL.md) 在测档前冻结。共 39 个开发机位，局部实验和演示图不能贡献整段耗时。stock9 运行 Blender 自带的自适应和高质量 OIDN。capture9 额外读出原始与降噪两层并用 Cycles 再渲染自动选中的至多两处亮峰密集区。所有补采使用独立种子，原始亮度和降噪层只用于决定区域和合成，渲染过程不加载参考图。数字 100 代表噪声阈值 0.01。

```sh
run_volume_batch "$t"/stock9.py phone,1024,100 stage,64,100
run_volume_batch "$t"/stock9.py phone,896,100,60,31,16 stage,56,100,56,60,36 perfume,80,100,36,1,11
run_volume_batch "$t"/stock9.py phone,896,100 stage,56,100
run_volume_batch "$t"/stock9.py phone,960,100 stage,52,100
run_volume_batch "$t"/capture9.py cy 96 100 31 6 36
run_volume_batch "$t"/capture9.py roi1024 96 100 31 6 36
run_volume_batch "$t"/search9.py 512 768 1024 1536 2048 1280 1792
run_volume_batch "$t"/capture9.py soft2048 96 100
run_volume_batch "$t"/run9.py native wisp filming perfume 1536 64 4
run_volume_batch "$t"/run9.py native wisp filming stage 64 8 7
```

search9 仅用于从同次 96 样本的独立试片中查找档位。所有对外速度用 capture9 从头重渲。补采方案的时间包括整幅底图、原生降噪、EXR 读写、选区、额外 Cycles 渲染、合成、显示变换。表中另列首帧次数、双方均非首帧的比值、计入 PNG 后的比值。启动 Blender、读取脚本等进程外时间不计入渲染秒数。每张图以自己的图像内容校验并缓存分数。名称相同的半组与最终 2048 合成图有样本重叠，不把它们当作三份独立参考。

## 诊断

```sh
run_volume_batch "$t"/run9.py profile
run_volume_batch "$t"/pilot9.py wisp 64
"$py" "$t"/alloc9.py wisp 64 "$q"/alloc64.csv
run_volume_batch "$t"/sweep9.py wisp 64 1024 1280 1536 1792 2048 2560 3072 3584 4096
run_volume_batch "$t"/sweep9.py wisp 96 1536 1792 2048 2560
run_volume_batch "$t"/sweep9.py wisp 128 1536 1792 2048 2560
run_volume_batch "$t"/repeat9.py run ../vol8/pilot control 24 0 16
run_volume_batch "$t"/repeat9.py run wisp new64 24 0 16
OFFSET=16 "$py" "$t"/repeat9.py score "$q"/fresh.csv 24 control new64
```

profile 把每个通道拆成独立命令缓冲区，百分比用于排查瓶颈。正式 release 使用正常合批。pilot9 记录 64 样本统计量。alloc9 先从这些统计量计算邻域，之后才拿实际高光位置统计覆盖率。sweep9 的小窗仅在测试二进制允许，最终验收和计时始终读取完整帧。shift9 用平移拟合诊断是否有统一的投影偏差，所有分数都使用原图的原位置。

方差核对使用第 36 帧凹月折面，128 方窗内只计中央 12 × 12 像素。每次只改种子，每个种子在两个版本使用相同的 512 样本。前 16 个开发种子还包括 32 样本更新一次的中间实验。后 24 个种子独立检验。paired9 按种子做配对自助抽样，不把 144 个相邻像素当独立观测。

```sh
run_volume_batch "$t"/repeat9.py run wisp m32 16 32
run_volume_batch "$t"/repeat9.py run wisp m64 16 64
"$py" "$t"/repeat9.py score "$q"/cadence.csv 16 pilot m64 m32
"$py" "$t"/paired9.py
```

## 同一构建的补测与汇总

```sh
run_volume_batch "$t"/run9.py native wisp filming phone 2048 16 7
run_volume_batch "$t"/run9.py native wisp mini phone 1024 16 4 16 31 60 51
run_volume_batch "$t"/run9.py native wisp mini phone 1024 16 6
run_volume_batch "$t"/run9.py native wisp glass96 perfume 1792 96 4
run_volume_batch "$t"/sweep9.py wisp 80 1280 1536 1792 2048
run_volume_batch "$t"/run9.py native wisp glass80 perfume 1792 80 5
run_volume_batch "$t"/run9.py native wisp glass1280 perfume 1280 80 4 56 11 60 51
run_volume_batch "$t"/run9.py native wisp glass1280 perfume 1280 80 5
run_volume_batch "$t"/capture9.py soft2048 80 100 31 6 36
run_volume_batch "$t"/capture9.py soft2048 80 100
```

```sh
"$py" "$t"/test_gate9.py
"$py" "$t"/proof9.py "$q"/out wisp
run_volume_batch "$t"/sampling9.py wisp "$q"/out
"$py" "$t"/verify9.py "$q"/out/proof
```

proof9 按构建指纹筛选内核版本。只有完整的 13 帧且满足共同验收的档位才可参与速度表。中间实验版保留在分档表，不参与最终排名。每个镜头分别对双方的通过档按总时间排序。原生 OIDN 在三个指定窗口任一失分就不能用于香水分母或分子。匿名包不参与调参，本轮的对照图不属于匿名盲看。

sampling9 将竖边和瓶身的带留白小窗单独导出为采样示意图，不把它们当作计时或验收图。最高档在 1280、1536、1792、2048 样本的竖边小窗里应当有相同的位置。报告中的 1080p 原图副本只在交付目录保存，仓库内的 200% 对照和分数保留图片对应的 SHA-256。

已经拿到报告时，以下命令仅用 Python 标准库复核整图、细闪门槛、构建筛选、获选计时和独立种子的汇总。重新从渲染像素计算所有指标仍需上述原始数据。

```sh
python3 bench/volume/v9/verify9.py reports/renderer-volume/round9/proof
```

## 不完整的计时断点

只有在一支片的双方都跑完且通过时才会写该片的倍数。尚未齐全时可在新目录用以下命令汇出当前进度，它会标出未完成场景。去掉 --available 时会严格要求三支片 78 行全部齐备。port_check9 只检查 R7 预发布光路差异的三方文本兼容性和已保存的 RNA 字段，不会替换内核。它需要本地存在对应的审查分支提交。

```sh
"$py" "$t"/proof9.py "$q"/snapshot wisp --available
"$py" "$t"/verify9.py "$q"/snapshot/proof --available
"$py" "$t"/port_check9.py "$q"/snapshot/proof/r7-trial.json
```

## 共享盘紧张时的续跑

本轮大批次按旧版的 6.5 GiB 起跑检查暂停。05:38 起只续跑第九轮已确定的整帧成图和三处瓶身小窗。每批至多三张 Neo 图或一张 Cycles 图。短批次的起跑空间按实际输出另计，普通任务保留 2.25 GiB 再加 256 MiB，临时多层 EXR 再多 128 MiB。除启动前检查，还每 0.45 秒检查剩余空间，低于 2.25 GiB 终止本次子进程并丢弃计时。原来的内存、锁、设备异常、冲突和超时检查保持开启。停止文件只能在核实原因后由操作者处理。已有原始记录不变，每次只补缺的帧。请勿同时运行两套续跑器。

```sh
mkdir -p "$q"/out/proof
run_volume_batch "$t"/bounded9.py wisp "$q"/out
"$py" "$t"/proof9.py "$q"/out wisp
"$py" "$t"/verify9.py "$q"/out/proof
```

磁盘恢复后，曾临时无损收纳的 361 份旧构建和诊断文件、60 份旧 NPY 与 AOV 都已还原到原路径，并逐项核验原始哈希。见 proof/restore-ours.log 和对应清单。之前交付的图片、留出帧和高采样参考缓存保持原状。验证 zstd 那一组的原文件时可以执行以下命令。

```sh
"$py" "$t"/cache9.py reports/renderer-volume/round9/proof verify
```
