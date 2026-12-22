# R27b 同噪声折算表

[口径原文](METHOD.md)在 `explore/renderer-integrated` 的 `ac2018774b7e2a85ab537cd65ad8775b0eeee0f1` 登记，时间为 2026-12-22 14:40:49 UTC。此脚本独立执行，只向标准输出写表。无需装依赖、导入渲染器或接触 GPU。

## 使用

下载 [noise_table.py](noise_table.py)，用 Python 3.9 以上版本运行。将第一行换成实际运行目录，下列命令在脚本所在目录生成三种格式。

```sh
RUN="/path/to/R27b-results"
python3 noise_table.py "$RUN/SCORES.json" > noise-table.md
python3 noise_table.py "$RUN/SCORES.json" --format csv > noise-table.csv
python3 noise_table.py "$RUN/SCORES.json" --format json > noise-audit.json
```

JSON 包含逐种子的双方热帧时间、噪声、热帧比及折算值。每台机器、每份运行目录单独导表。保持原目录结构，勿将输出重定向到输入文件。

- `SCORES.json` 是唯一命令行入口，其中没有逐种子噪声。脚本自动回读相邻的 `run.json`、各景 `input.json`、`done.json`、帧目录内全部 JSON，以及 `tickets/<计时票>/lease.json`。单独拷出汇总文件无法还原折算值。
- 核对登记、清单、测量摘要、同票配对、参考绑定、完整帧和种子、热帧时间及通过数。版本或登记不符时退出，个别场景缺证据时保留原表并写明不折算的原因。独立源码复核无计时贡献，其超限记录单列。冻结评分器仍负责原始图像、物理、人工及其他验收。
- 原认证倍数只抄录冻结表的 `ratio`。热帧比与折算列仅供诊断。短片计时包括全部 181 帧，画质按 19 帧抽样验收。

## 脚本核验

运行 `python3 test_noise_table.py` 可重跑 [9 项合成记录测试](test_noise_table.py)，覆盖中位数次序、偶数种子、无效输入、短片覆盖、未过项、版本混用、证据修改、单独汇总文件、参考及命令超限。

[R27 试跑验证表](TRIAL-CHECK.md)仅用 `--trial` 生成。原始试跑汇总文件 SHA-256 为 `acfb0f22c743caefc8114bee1c4b4603affc28368b71d36a6004ae7f4ead03ea`。原表 18 行判定、原因、认证倍数逐行一致。三景共 12 对有效计时以十进制高精度从热帧数组另算，三行中位数误差均小于 10⁻¹⁴。其余 15 行缺完整计时，无折算值。

**读表示例，仅限 R27 试跑。** 音箱的两边各自先取中位数再相除为 2.312×。逐颗相除再取中位数为 2.421×，逐颗按噪声折算后为 2.343×。所以每颗折算值都降低时，折算列仍可能高于原表热帧比。音箱线性 0/6、细节 8/72，仍未过。
