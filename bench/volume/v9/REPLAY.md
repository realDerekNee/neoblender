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
run_volume_batch "$t"/capture9.py soft2048 80 100 31 6 36
run_volume_batch "$t"/capture9.py soft2048 80 100
```

```sh
"$py" "$t"/test_gate9.py
"$py" "$t"/proof9.py "$q"/out wisp
```

proof9 按构建指纹筛选内核版本。只有完整的 13 帧且满足共同验收的档位才可参与速度表。中间实验版保留在分档表，不参与最终排名。每个镜头分别对双方的通过档按总时间排序。原生 OIDN 在三个指定窗口任一失分就不能用于香水分母或分子。匿名包不参与调参，本轮的对照图不属于匿名盲看。
