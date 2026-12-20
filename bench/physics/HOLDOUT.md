# 留出验收与倍数口径

从 `explore/physics-audit` 的干净工作树根目录执行。依赖见 [README](README.md)。所有时间由审查方在同一台 Mac 串行实测。正式赛道是统一静帧 API 的热渲染，单帧重建场景后调用渲染器。首帧启动、导入导出、专有的图求值、毛发与超大实例加速、视频重投影和编码还要在各自入口另测，不能由这里的数推算。

## 一轮只抽一次

1. 评审方收齐所有候选提交和设置，两档分别登记。先 fetch 目标引用，`freeze` 固定本地解析出的完整 SHA、档位、脚本摘要、预算与阈值。把输出摘要和 `freeze.json` 留在同一个有时间记录的评审记录中。
2. 候选冻结之后，评审方执行一次 `draw`。系统抽取 256 位随机数，先独占写入 `nonce.json`，再按协议生成十帧和独立种子。将场景摘要记入该记录，开测前保管好实际题面。参测方不得自选目录重抽。空目录保护无法替代第三方保管和登记。
3. 执行 `run`，完整保留成功和失败的记录。每个视图通过共享 FIFO 排队，随后由 `lock.sh` 调用 `shlock` 独占 GPU，退出时仅释放自己的锁。若驱动报错、磁盘不足或锁丢失，保留本次记录并标注中断。禁止通过换题、删掉慢帧、替换一张图或修改阈值来补成绩。
4. `score` 由原始线性帧重算并检查保存的成绩，逐帧核对 Cycles 设备、Blender 版本、记录的均值，以及 Neo 的源码提交、采样设置和后端。使用抽题时同版本的脚本复算，脚本摘要变化会中止验收。公开 `freeze.json`、`nonce.json`、`scenes.json`、`builds.json`、`result.json` 和 `renders/`。对应场景从此只作回归。任何候选更新都需先冻结所有版本再抽新题。多人比较必须共享一次抽取与同一份 Cycles。

```sh
H=bench/physics/holdout.py
D=.audit/blind-001
python3 "$H" freeze "$D" --tier full --profile product \
  origin/explore/renderer-core origin/explore/renderer-integrated
# 记录第一条命令输出，作为下方 FREEZE 的值
python3 "$H" draw "$D" "$FREEZE"
# 记录第二条命令输出，作为下方 DRAW 的值
python3 "$H" run "$D" "$DRAW"
python3 "$H" score "$D" "$DRAW"
```

以下是小规模的流程自检。可在任意干净的同仓库审查工作树执行。`HEAD` 可以换成任何本地可解析的被测提交。

```sh
H=bench/physics/holdout.py
D=.audit/smoke-001
F=$(python3 "$H" freeze "$D" --tier smoke --profile physics HEAD)
S=$(python3 "$H" draw "$D" "$F")
python3 "$H" run "$D" "$S"
python3 "$H" score "$D" "$S"
python3 -m unittest discover -s bench/physics -p 'test_*.py'
```

`smoke` 使用 96 × 54、一个种子、16 spp 及两个独立的 128 spp Cycles CPU 参考。它允许用 `--smoke-probes` 提供已有统一验收的单目标构建记录，逐个核对提交和二进制摘要。其 `speedup` 恒为 null。正式档禁止预制探针。

## 题面与计时范围

- 每轮生成彩色反光墙后方的间接照明、微光挡板、23 至 49 盏有色面灯、斜置粗糙金属、粗糙折射体与条纹、有限镜面反射小灯、759 个独立小物体以及三帧前景移动遮挡。随机参数包含相机、几何位置、尺寸、粗糙度、折射率、灯位与功率。连续帧仅移动前景，沿用相同采样种子。三帧用于检查变化误差。场景包直接提供三角网格、灯光、相机与材料，其他入口可读同一份包，不能沿用本工具的计时结论。
- 正式档固定 640 × 360。每帧 3 个相同预算种子，每个 128 spp。两端均使用 Metal，按 [两档设定](profiles.py) 关闭自适应和降噪。参考为另两个互不相交的 1024 spp Cycles 种子的线性均值。产品档另为两引擎各跑一次相同种子及预算、只关钳制的对照，损失按 `1 − Σ开启 / Σ关闭` 计算。物理档钳制为零。计时对照和高样本真值分开保存。
- 每个相机和种子先预热一次，再计 3 次渲染调用。Neo 计 `render_pathtrace_with_stats`，含内部预处理、输出变换和线性帧内存快照。Cycles 计 `bpy.ops.render.render(write_still=False)`。两边均排除进程启动、JSON 加载、外部建场景与文件写入。最后一次计时的输出用于评分。按帧轮换引擎顺序。每种子取 3 次中位数，每帧取 3 个种子的中位数，等权完成整套工作量。只有全部通过时给出 `ΣCycles秒 / ΣNeo秒`。任一帧或种子缺失、运行失败、换设备、重复或质量不合格均无倍数。设备核验依赖同一台机器上运行记录的 Cycles 设备名称和 Neo 的 Metal 后端标签，不验证物理机器序列号。退出 1 表示正式测量未过门槛，不能把退出成功的自检当成合格的正式测量。
- 这里固定相同 spp 与相同配置。只支持在这些预算下通过下表的比较。不同采样器的随机序列、BSDF 实现和调度并非逐位相同。光路裁剪范围和样本数等参数见 [profiles.py](profiles.py)。离线高样本差值不是产品级视频或整机端到端的保证。

## 线性判据

每帧每种子同时检查 Neo 和同预算 Cycles。两边分别与独立高样本参考比较。所有阈值在 `blind.py` 中登记。单项失败也不剔除样本。`result.json` 内误差以小数保存。

|项目|上限|
|---|---|
|整帧有符号亮度偏差绝对值，RGB 等权|2%|
|最差单通道均值偏差|3%|
|4 × 4 网格最差块最差通道均值偏差|6%|
|参考最暗 25% 像素的均值偏差|6%|
|整帧 RGB NRMSE|10%，同时不高于同预算 Cycles 加 0.5 个百分点|
|两份高样本参考的半差 RMS / 真值 RMS|3.5%|
|两个连续变化的差分误差 RMS / 当前真值 RMS|12%|
|两端钳制损失率之差|1 个百分点|
|非有限数、低于 −1e−6 的负通道、孤立亮点|0|

分母下限按全帧真值均值计算，通道用 1%，块和暗部用 5%。孤立点需同时超过 3 × 3 中值的 8 倍、全局均值的 2 倍和 1e−4，且邻域内只有一个此类点。真发光点也可能被标出，保留失败记录供复核。更改判据要发布新协议并重新冻结。

## 定位未过的帧和种子

运行结束后，可以从原始线性帧复算并导出明细。沿用本轮的目录和抽题摘要。

```sh
python3 bench/physics/holdout_report.py "$D" "$DRAW" --out "$D/tables"
```

- `frames.csv` 包含每位候选、每帧、每种子、每个引擎的误差、计时中位数、钳制损失率和失败项目。共同的 Cycles 记录随每个候选重复，统计基线时按帧号和种子去重。帧名、种子序号从零起，`seed` 是实际种子。
- `failures.csv` 每行对应一项失败。比例以小数保存，有符号能量偏差按绝对值判断。`excess` 为 Neo 的 NRMSE 减同预算 Cycles 的 NRMSE，`clip_gap` 为两侧钳制损失率之差的绝对值。两者乘 100 得百分点。`isolated` 按像素、`negatives` 按通道计数。
- 两张表由已登记的计分脚本复算。输入或保存的成绩不一致会中断导出。有质量失败时依旧导出表格并返回 1。倍数只取 `result.json` 中的 `speedup`，空值代表不发布。

## 抽题后追加的候选

只把原冻结清单中的提交计入正式成绩。补测使用同一份参考、同预算 Cycles 和逐种子关闭钳制的对照。补测的 Neo 目标帧与对照必须单独存放在 `EXTRA/renders/fNN/{target,off}/<binary>/`，每帧两组都已写完才落 `complete` 文件。补测目录另存 `registration.json`（ref、revision、draw）与独立的单条 `builds.json`。从审查工作树执行：

```sh
python3 bench/physics/supplement.py "$D" "$EXTRA" "$DRAW" --out "$EXTRA/tables"
```

脚本会重新核验封存摘要，在临时目录只读配对并调用原评分函数。导出的表与正式结果同格式。即使 `quality_passed=true`，后加入的候选也没有和原队列的轮转计时，`eligible=false` 且 `speedup=null`。退出码 1 表示质量门槛未过。重新抽题时可将补测提交预先列入新一轮。
