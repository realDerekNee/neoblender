# 第八轮复验

> 下面命令读取的 `reports/renderer-volume/` 证据不在 `v0.2-dev` 上，留在 `explore/renderer-integrated`。先恢复：`git checkout 9ef956ac -- reports/renderer-volume`（[在线查看](https://github.com/realDerekNee/neoblender/tree/9ef956ac45db03830974ec944cadf104a9fc4a34/reports/renderer-volume)）。

在 explore/volume-light 上运行，工作目录为仓库根目录。沿用前轮 Mac Studio 的 Blender 5.3、缓存和目录布局。盲测只在封包时读完整的新参考。下列命令分别执行，不要把整段 shell 包进同一把 GPU 锁。先准备下文所述的 matched 和 pilot 两个构建。matched 也要先跑 window8.py，供重复实验复用。

```sh
v=bench/volume
a=$v/v8
b=target/vol8
py=../.nb-vol/py/bin/python
export PYTHONPATH=$a:$v/v7:$v/v6:$v/v5:$v/v4:$v/v3:$v/v2:$v
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4
mkdir -p "$b"
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --disable-autoexec -t 2 \
  --python-exit-code 1 -P "$a"/read_blends.py -- "$b"/saved.json \
  target/vol2/editable/{perfume,phone,stage}.blend target/vol4/export/Glass-Studies/crescent.blend
"$py" "$a"/compile8.py pilot
"$py" "$a"/validate8.py pilot "$b"/out/proof
"$py" "$a"/session8.py test pilot normal metal
"$py" "$a"/window8.py pilot
"$py" "$a"/confirm8.py pilot matched
"$py" "$a"/repeat8.py "$b"/out/proof
"$py" "$a"/pipeline8.py pilot 1792 144 42
"$py" "$a"/session8.py native pilot perfume,1792,144,2,31,36,6 crescent,1792,144,1,36
"$py" "$a"/crops8.py pilot "$b"/out
"$py" "$a"/details8.py pilot "$b"/out
```

只有已完成的批次才能续用，构建同名标签时会拒绝覆盖。pilot 对应 9032468。matched 是 3991ba2 控制，单独构建时在同一路径使用那一版渲染器源码，保留本目录的启动脚本。手机没有嵌套液体，80 起步的低档初筛用 matched，4096 档以 pilot 冻结组的正式计时为准。舞台和手机 96 起步的测试都使用 pilot。两处窗口的 CPU 旧路径诊断使用另行加入探针的 parts。最终核心的测试程序也能用 NB_GUIDE_STEP 设为 4、16、32 或 64，重做 Metal 预采样实验。每次改值使用新的窗口目录。成片程序固定为 16。

## 原始光路

```sh
"$py" "$a"/branches.py cycles 4
"$py" "$a"/offline8.py cycles 8
"$py" "$a"/offline8.py pilot 24
```

CPU 侧只用两个低优先级线程。用 12 × 12 原分辨率窗口，Cycles Light Pass 的彩色项乘回反照率，拆成反射、透射及其余项，逐像素检查合计。原生按首个实际材质事件拆分，类别边缘和 Cycles 的路径标志不保证一一对应。合计才是对外能量。CPU 的小窗口裁掉了邻域，不能代替 Metal 有边缘缓冲区的成片复测。图像对照按原始 AgX PNG 生成。

## 计时和匿名组

```sh
"$py" "$a"/session8.py cycles phone,31,512,100 stage,36,32,100 perfume,36,32,100
for row in phone,1024,100 stage,64,100 perfume,64,100 perfume,128,100
do
  args=()
  for i in 31 36 6 60 1 11 16 21 26 41 46 51 56
  do
    args+=("${row%%,*},$i,${row#*,}")
  done
  "$py" "$a"/session8.py cycles "${args[@]}"
done
"$py" "$a"/search8.py matched phone
"$py" "$a"/search8.py pilot stage
"$py" "$a"/rim8.py pilot
"$py" "$a"/search8.py pilot perfume
"$py" "$a"/midpoints8.py cycles
"$py" "$a"/midpoints8.py pilot
"$py" "$a"/glint_limit.py
"$py" "$a"/glass8.py "$b"/out pilot
"$py" "$a"/packet8.py freeze pilot '{"phone":[4096,80],"stage":[112,0],"perfume":[1792,144]}'
"$py" "$a"/take8.py pilot
"$py" "$a"/evidence8.py "$b"/out pilot
"$py" "$a"/summarize8.py "$b"/out/proof
"$py" "$a"/verify8.py "$b"/out/proof
"$py" "$a"/session8.py blindref
"$py" "$a"/packet8.py render pilot
"$py" "$a"/edition8.py "$b"/out/proof
"$py" "$a"/packet8.py issue edition "$b"/out
"$py" "$a"/races8.py "$b"/out
```

Cycles 参数依次为场景、帧号、样本上限、阈值乘一万。原生参数为场景、上限、起步、批大小和各帧号，起步 0 表示固定采样。实际计时会受混批顺序、首次启动和机器负载影响。原始日志与逐帧表保留这些信息。前轮开发帧的参考分组不重新计时。glint_limit 使用同相机的边框渲染，不向计时表写任何条目。

新匿名组固定用第二组机位。封包工具只在本机 target/vol8/edition/sealed 中写随机答案，对外输出文件只含匿名数据。只向审片者提供单独的 ZIP。重跑时复用已冻结的分配。

复算已发布的每档结果只需 Python 3 标准库。用 `python3 bench/volume/v8/verify8.py reports/renderer-volume/round8/proof` 检查 13 帧覆盖、逐档失败帧、两半阈值、渲染原始记录和通过档的配对总耗时。该检查不重算图像指标，不读取盲测文件。

本轮在共享盘空间不足时压缩了本分支的旧缓存，后缀 .v8z。当前保留压缩的内容限于 target/vol2/hero/v5-* 下的 324 份旧浮点缓存，恢复约需 2.16 GiB。原始 PNG、场景、当前计时、盲测和第 36 帧香水、凹月原始样本不受影响。若需在本机重新拆分旧样本、补旧层或读取先前浮点缓存，先在有足够空间时运行下列命令。需要 NumPy 和 zstd，工具检查 SHA-256 和逐字节回读。恢复要求剩余至少 9 GiB，空间不足时可续跑。CSV 复算、直接看图、盲测均不依赖旧浮点缓存。

```sh
../.nb-vol/py/bin/python bench/volume/v8/restore8.py verify
../.nb-vol/py/bin/python bench/volume/v8/restore8.py restore
```
