# 第九轮复验

这组实验沿用第八轮的本机数据目录。先按 [第八轮说明](../v8/REPLAY.md) 准备场景、原始光路设置、八个独立种子生成的两半参考、原始 2048 参考、旧版构建和时间记录。独立种子对照要保留第八轮的 pilot 测试二进制。脚本按原文件的 SHA-256 校验四个工程，使用 1920 × 1080、AgX 和工程里的光路参数。曝光和光源与生成参考的脚本一致。

从仓库根目录执行下列命令。队列沿用 v7 的进程检查、内存保护、磁盘检查和共享 GPU 锁。每个短进程都独立申请，用完先释放再冷却。遇到其他工作抢占时丢弃本批计时并重做。日志中的退出码 75 或 77 属于这些无效批次。出现其他异常会写入 target/vol9/stop，先查日志和设备状态再决定是否恢复。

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

## 三支片

[共同验收](PROTOCOL.md) 在测档前冻结。共 39 个开发机位，局部实验和演示图不能贡献整段耗时。stock9 运行 Blender 自带的自适应和高质量 OIDN。capture9 额外读出原始与降噪两层并用 Cycles 再渲染自动选中的至多两处亮峰密集区。所有补采使用独立种子，原始亮度和降噪层只用于决定区域和合成，渲染过程不加载参考图。数字 100 代表噪声阈值 0.01。

```sh
run_volume_batch "$t"/stock9.py phone,1024,100 stage,64,100
run_volume_batch "$t"/stock9.py phone,896,100,60,31,16 stage,56,100,56,60,36 perfume,80,100,36,1,11
run_volume_batch "$t"/stock9.py phone,896,100 stage,56,100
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

共享盘空间波动时，本轮把本分支第二轮的 38 份旧诊断 NPY 和第三至五轮的 22 份旧诊断 AOV 也按第八轮格式无损收纳，合计释放 1148479792 字节。没有改动原始图像、场景或留出集。每项转换已做 SHA-256 和逐字节回读，可按第八轮 REPLAY.md 中的 restore8.py 恢复。当前轮脚本无需展开旧 AOV。

另有 84 份可重建的旧 Cargo 缓存已逐字节核对并以 zstd 收纳，位于 target/r3、target/vol5/upstream/.audit/target、target/vol7/upstream-r6/.audit/target 下，后缀 .rlib.zst 或 .rmeta.zst，仅涉及这些旧缓存。完整映射与原始 SHA-256 见报告 proof/old-artifacts.log，路径相对于 target。需要旧文件时可对单个文件执行 zstd -d。当前构建不依赖它们。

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

本机另将早先工作目录中的中间二进制、Cargo 编译缓存和旧诊断文件无损收纳。包含上面的 84 项在内，共 361 项按 zstd 逐字节还原，完整内容和路径按报告 proof/old-artifacts.log、old-binaries.log、old-diagnostics.log 所列的 SHA-256 核验。已交付图像、场景工程、逐批参考浮点缓存和留出组均保留。当前轮复算不需要恢复这些旧路径。如果要重跑更早轮次，在磁盘空间充足时可用下列命令。expand 保留压缩文件，拒绝覆盖不同内容的现有文件。第八轮的 .v8z 使用其自己的 restore8.py。

```sh
"$py" "$t"/cache9.py reports/renderer-volume/round9/proof verify
"$py" "$t"/cache9.py reports/renderer-volume/round9/proof expand
```
