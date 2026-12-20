# Sprite Fright 双种子验收

在仓库根目录使用已经编译的同一份 release 可执行文件。依赖与 [主说明](README.md) 相同。对照图额外依赖 Python 的 `opencolorio`。机器上的 Blender 要有与原项目匹配的 Filmic 配置。原例是官网 Blender 3.0 的 `Blender-3.0.blend`，帧 155、画幅 2∶1。保留工程相机、图层开关、材质、曝光、合成和光路预算。禁用工程脚本、文件输出节点、序列编辑器、采样自适应、运动种子和降噪。原始工程保持只读。

## 实验

每次使用新目录。运行前导出 `BLENDER` 和 `NB_BENCH_LOCK`，见主说明。不要在整段脚本外再套锁。每层一次锁覆盖捕获和两个种子，两个种子都用同一份求值几何。比较器没有给渲染器提供参考图的接口。压缩程序校验解压后的 SHA-256，与验证和评分一样在锁外执行。所有会测时的步骤都要使用锁。

```sh
src=../render-layers-cache/sprite30/Blender-3.0.blend
root=target/paired-r2
mkdir "$root"
python3 bench/layers/run.py "$src" "$root/inspect" --inspect
python3 bench/layers/paired.py "$src" "$root/pair" --graph "$root/inspect/graph.json" --archive
bench/layers/lock.sh python3 bench/layers/paired.py "$src" "$root/pair" --graph "$root/inspect/graph.json" --assemble
cycles_film() {
    mkdir "$root/$1" || return 1
    job=$(printf '{"out":"%s","height":480,"spp":%s,"seed":%s,"metal":true}' "$root/$1" "$3" "$2")
    env -u PYTHONPATH bench/layers/lock.sh "$BLENDER" -b --factory-startup -Y -t 6 \
        --python-exit-code 2 --debug-cycles "$src" -P bench/layers/reference.py -- "$job" >"$root/$1/cycles.log" 2>&1
}
cycles_film ref-a 233 512
cycles_film ref-b 9941 512
cycles_film low-a 42 16
cycles_film low-b 83 16
set -- --high "$root/ref-a" "$root/ref-b" --low "$root/low-a" "$root/low-b" \
    --neo "$root/pair/neo-42" "$root/pair/neo-83"
python3 bench/layers/quality.py "$root/score" "$@"
config=/Applications/Blender.app/Contents/Resources/5.2/datafiles/colormanagement/config.ocio
python3 bench/layers/proof.py "$root/score" "$config" "$@"
```

`paired.py` 默认 480 高、16 spp、种子 42 和 83。单层重跑用 `--layer` 加工程中从 0 开始的层号。只有确认输入完全相同才用 `--reuse` 跳过该层重新求值，配合 `--tag` 新建试验名。正式对照会核对每层的渲染器二进制、场景摘要、画幅和采样。切换捕获代码需要重新捕获。命令中 `--archive` 需要额外空间存放校验中的文件。

## 如何判断

- `reference.csv` 记录两张独立高样本参考的差值。记两图为 H₀、H₁，线性均值为 H。均值的噪声 RMS 粗估为 RMS(H₀−H₁)/2。原像素和 2、4、8 像素方块的统计分列。6% 是借用物理审查全帧空间误差线的提示，不能据此宣称通过物理验收。
- `quality.csv` 对每个引擎、区域列出两个计时样本 A 和 B 的 NRMSE。正式误差是两个单帧 MSE 的平均值开根再除以 RMS(H)，不将 A、B 先混合。两种子误差均不高于 Cycles 才算两次都通过。再用 H₀、H₁ 各自打分检查换参考是否翻转排名。通道一律用未裁剪的场景线性 RGB。参考噪声占误差的比例也有单独一列。
- 单帧随机噪声用 RMS(A−B)/√2 估计。可复现偏差的平方用 mean((A−H)(B−H)) 减去参考均值噪声方差估计，假设种子独立同分布。负估计原样保留，显示 RMS 时下限取零，不能解释为偏差已消失。`cross_nrmse` 另用两个独立参考的残差乘积估计去除参考噪声底后的误差。合成非线性也会产生采样相关偏差。
- `blocks.csv` 单列低频偏差，绝不替代原像素成绩。`passes.csv` 是逐通道、逐种子与两个参考各自的差异，含 Cryptomatte 按 ID 提取的覆盖率。`masks.csv` 比较透明度和深度覆盖。雾边使用首个高样本参考的有效深度掩码，膨胀与腐蚀各三像素后取差集。脸、脸颊、马尾、手和叶片使用合成水平翻转前的固定坐标框。
- `graph.csv` 将每次 Cycles 的图层输入原生合成器，与 Blender 自己的合成结果单独比较。只用于定位合成误差。图片使用原工程 Filmic，前后雾和植被另标出共同的曝光增益。
- 计时取自 `neo-timings.json` 和各目录的 `reference.json`。Neo 的单帧冷启动包括全部图层捕获、当次追踪和合成写盘。第二种子可以复用捕获，报告中分列。Cycles 包含渲染和写盘。两边启动边界不同，排队和锁冷却均不计入，存在其他渲染进程的样本不作加速结论。
