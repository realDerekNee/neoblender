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
python3 bench/layers/paired.py "$src" "$root/pair" --graph "$root/inspect/graph.json" --assemble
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
python3 bench/layers/material_scores.py "$root/score/materials.csv" "$@"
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

## 换参考、遮罩和显示变换

对两个固定样本种子，分别取 512 spp 的两张单独参考。记录 Neo 的单帧均方误差减去同种子 Cycles 的均方误差，共四个值。四个都非正才把 `all_four_pass` 置为真。`best_gap_mse` 和 `worst_gap_mse` 保留其极值。两个重复样本无法给出所有随机种子上的保证。

还可以直接计算多大程度的参考误差能改变排名。对同一档的 Neo 图 N 和 Cycles 图 C，记 D = C−N。参考 H 到两结果等距平面的有符号 RMS 距离为 mean(D × ((N + C)/2 − H))/RMS(D)。正数表示 Neo 更近。参考的任何扰动，只要 RMS 小于该距离的绝对值，都不足以翻转该次排名。`margin_a_rel` 和 `margin_b_rel` 按 RMS(H) 归一化，`margin_a_floors` 和 `margin_b_floors` 除以参考双种子噪声估计。估计量没有置信上界，倍数不能作为显著性概率。两结果相同或分母为零时相应值留空。

`materials.csv` 使用 Foreground 两次 Neo 首命中材质一致的像素，剔除不足 16 像素和参考全黑的分组。这个诊断可以把脸部进一步分解成皮肤、眼睛和口腔来检查，容易遗漏边界和未命中的材质。正式成绩仍然使用整图和固定坐标。该工具只读取保留首命中网格号的 NBF3，Sprite Fright 原工程四层都没有请求 Vector。

`pass-pairs.csv` 将 `passes.csv` 按通道、测试种子和参考种子配对。ID 用按位错配率，其他诊断用 MAE。只有双方都有值的组合计入 pairs，完整对照为 4 组。wins_or_ties 是 Neo 不高于同档 Cycles 的次数，均值列按组合等权。此表不改变正式整图分数。

`masks.csv` 记录平均覆盖、连续误差及二值轮廓。二值轮廓同时保留半覆盖错分率，并用 Alpha 大于 0.01 或有效深度标记大于 0.5 比较交并比。空集对空集留空。薄雾遮罩的峰值可能不到 0.5，仅看半覆盖会把漏掉整层误判成完全一致。

`proof.py` 生成的 `display.csv` 以每张图独立经过 Filmic、sRGB 和 8 位量化后的 RGB 编码值计误差。此处参考为两张编码图的均值，`ref_mean_noise_rms` 和 `individual_rmse` 的量纲均为 0–255 的编码级。对照图中的高样本参考则先在线性空间平均再显示。`bias.png` 用 8 × 8 方块观察线性亮度差，橙色偏亮，蓝色偏暗。左下角给出两份高样本差值的一半。`opacity.png` 对照原始 Alpha 和有效深度区域。

## 阴影和运动专项

先按主说明生成 `target/effects.blend`。通过 `moving.py` 在 Chrome 上加入逐帧变化的形态键，并在同一灯上使用不同的接收和投影集合。用 `links_control.py` 每次仅解除一种链接，保持其它设置不变。下列小场景的 Cycles 参考使用 CPU，所有渲染仍经过共享锁。

```sh
"$BLENDER" -b --factory-startup -Y --python-exit-code 2 target/effects.blend \
    -P bench/layers/moving.py -- "$root/moving.blend"
"$BLENDER" -b --factory-startup -Y --python-exit-code 2 "$root/moving.blend" \
    -P bench/layers/links_control.py -- "$root/controls"
effect_run() {
    bench/layers/lock.sh python3 bench/layers/run.py "$1" "$2" --height 144 --spp 128 --seed 42 --reference
}
effect_run "$root/moving.blend" "$root/moving"
effect_run "$root/controls/receiver_collection.blend" "$root/receiver"
effect_run "$root/controls/blocker_collection.blend" "$root/blocker"
python3 bench/layers/effect_scores.py "$root/moving" "$root/score" \
    --receiver "$root/receiver" --blocker "$root/blocker"
```

`motion.csv` 逐分量检查相同物体索引的像素和向内腐蚀两像素的区域。静止对象的参考向量为零时使用绝对误差。`links.csv` 比较解除链接造成的 RGB 变化，列出两个变化向量的 RMS、余弦相似度与逐像素误差。参考或测试的响应为零时，余弦留空。计算区域和同档设置随表保留。

`motion-outliers.csv` 逐像素列出四分量差向量的欧氏长度超过 1 像素的点，含双方原始向量、Alpha、首样本对象索引和占全幅平方误差的比例。索引相同不能证明覆盖率相同。运动向量会累积后续相机采样，首个采样未击中时索引仍可能同时为零。报告保留未分组的全幅结果。

## 遮罩小场景

固定相机，透过一张完全透明的挖空面观察八张透明度不同的挖空面。背后另有一张不透明挖空面。两份工程只改变 `min_transparent_bounces`。在卡片中心各取 6 × 6 像素，单列 Alpha 和深度。当第二张卡片透射率为 T 且此时允许终止时，进入下一张不透明挖空面的路径继续概率为 √T。遮罩权重在路径补偿前写入，损失的权重期望为 T(1−√T)。若仍在保底反弹次数以内，期望值为零。这个推导只覆盖此处的中性透明卡片。

```sh
"$BLENDER" -b --factory-startup -Y --python-exit-code 2 -P bench/layers/matte.py -- "$root/thin"
for j in 0 1; do
    bench/layers/lock.sh python3 bench/layers/run.py "$root/thin/matte-$j.blend" \
        "$root/thin/matte-$j" --height 24 --spp 256 --seed 42 --reference
done
python3 bench/layers/effect_scores.py "$root/moving" "$root/score" \
    --receiver "$root/receiver" --blocker "$root/blocker" --thin "$root/thin"
```

新的 Blender 对照在图层清单内记录主文件 SHA-256。对缺少该字段的早期双种子实验，`quality.py` 要求用 `--legacy-source` 指定原文件，逐一核对四份原始日志的加载路径，再校验文件摘要和两份原生清单。每次计时记录也必须与相应单层的记录完全一致。原始图像和日志始终保留。

## 在本机用第二轮已交付的 EXR 复算

从本工作树根目录运行。这里读取原始结果，不启动渲染器。压缩报告包中只有预览与表格。原始 EXR、原工程、捕获记录和原日志在本机。分材质工具还需要临时目录中的原生浮点通道文件。

```sh
pub=../../neoblender-render-layers/r2
set -- --high "$pub/ref-a" "$pub/ref-b" --low "$pub/low-a" "$pub/low-b" \
    --neo "$pub/neo-42" "$pub/neo-83"
python3 bench/layers/quality.py target/r2-check "$@" \
    --legacy-source ../render-layers-cache/sprite30/Blender-3.0.blend
python3 bench/layers/proof.py target/r2-check \
    /Applications/Blender.app/Contents/Resources/5.2/datafiles/colormanagement/config.ocio "$@"
python3 bench/layers/effect_scores.py "$pub/effects/moving-3" target/r2-check/effects \
    --receiver "$pub/effects/rcv-3" --blocker "$pub/effects/blk-3" --thin "$pub/effects"
```
