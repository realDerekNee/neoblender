# R5 物理移植与本机复测

**指定的物理 45 项和小灯 6 项全部通过。** 统一脚本还检查 9 个 Cycles 场景。均值 9/9，空间误差 7/9。两项玻璃焦散超限，完整脚本返回 1。未调采样预算，也未用高采样结果替换这次记录。

[物理明细](checks.csv)　[小灯明细](needle.csv)　[对照明细](cycles.csv)　[汇总](summary.csv)　[能量与亮点](energy.csv)　[离线证据](evidence.zip)

## 顺序和边界

第十三轮最后一次计时已释放 GPU，[视频报告](../round13/README.md)封存于 `ea1238b8`。随后从 `origin/audit/port-r5-video-10x` 按顺序 cherry-pick，无冲突。移植后的 `crates` 与 `bench/physics` 对源分支 `3c345bae` 的 Git 差异为空。仅提交到 `explore/video-10x`。

|上游|本线|内容|
|---|---|---|
|`d4122869`|`0515edd2`|十类随机对拍修复及输入|
|`7fc56b39`|`f85da127`|含雾终端灯在钳制与未钳制两档的回归|
|`8294627b`|`6488a211`|多面灯的选灯概率和反向 MIS|
|`3c345bae`|`709a556b`|适配本线的 Metal 发光体和采样接口|

本次物理检查针对移植后的共享静帧路径。第十三轮的全部视频速度和画质数据均在移植前获得。没有用这份静帧成绩代替视频回归，也未单独重放 23 盏面灯的业务原帧或重跑所有随机对拍。

## 测量

以 `709a556b73725adac2d746d4da7f96a57c787128` 为待测对象，使用 `explore/physics-audit@6a955c57` 的 `bench/physics/accept.py --profile physics`。[清单](manifest.json)标记为 `native`。在本机 Mac mini 用 Blender 5.3.0 重新产生 Cycles CPU 参考。Neo 使用 Metal，检查全部 52 个图像输入的设备、种子、采样数、无降噪设置和 24 条互易性记录。采用本机公共 FIFO，排队 365.04 秒，取得 GPU 后持有 2.93 秒。[锁回执](lease.json)

|检查|实测|条件|
|---|---:|---|
|通用物理|45/45|原始逐项阈值|
|小灯|6/6|3 个种子的镜面能量偏差最大 0.066824%，负值、非有限值和孤立亮点均为 0|
|Cycles 均值|9/9|Cornell 每种子 2,048 spp，其余每种子 512 spp，每景两种子|
|空间误差|7/9|NRMSE ≤ 6%。port2 为 26.335%，port60 为 6.747%|

额外运行 29 项 CPU 测试，均通过。含多面灯的正反向概率一致性、37,888 个灯面命中、720 对反射方向、雾中终端灯的两档回归、环境贴图和视频快门。终端灯功率放大 100 倍时，有雾的物理档亮度约为 100.00 倍，产品档约 10.14 倍。[物理与雾](native-tests.txt)　[光源与传输](transport-tests.txt)　[环境与快门](video-tests.txt)

## 复核

离线复算用 Python、NumPy、SciPy，解包到本工作树的 `.experiment`。证据包包含输入、场景线性 RGB、原始程序记录和审查分支的评分源码。包内不保存五张待复算分表。校验器要求从原始图重建各表并逐字节核对，包括原始失败标记。校验器返回 0 表示重现结果。

```sh
d=reports/video-10x/r5-port
python3 "$d/verify.py"
```

要在这台 Mac 上重新渲染，使用全新临时目录。将审查脚本的锁入口在临时目录内替换为本机公共队列包装，只有明确使用 CPU 的 Cycles 参考走 CPU。探针进程限 225 秒。每次重跑都需独立排队，若刚使用过 GPU，放锁后间隔至少 31 秒。

```sh
d=reports/video-10x/r5-port
mkdir -p .experiment
r=$(mktemp -d "$PWD/.experiment/r5-replay.XXXXXX")
git archive 6a955c57 bench/physics | tar -xf - -C "$r"
cp "$d/lock.sh" "$d/queue.py" "$r/bench/physics/"
export R5_PYTHON=$(command -v python3)
"$R5_PYTHON" "$r/bench/physics/accept.py" --repo . --ref 709a556b --profile physics --out "$r/results"
```
