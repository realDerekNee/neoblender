# NeoBlender 第五轮 · 最后一次首稿盲测

**两档未同时过线。[#75](https://github.com/realDerekNee/neoblender/pull/75) 只保留参数和报错修法。[#74](https://github.com/realDerekNee/neoblender/pull/74) 保留为草稿存档。** 两个 PR 都未合并。这里是实验分支。

下表左侧基线为 main `ad525418`，右侧为测试候选 `80136e84`，均用 GitHub CI 生成的独立二进制。盲评是对测试候选的评价。收缩后的 `09258587` 没有继承这份成绩，也没有再出第六轮。

| 思考档 | 首次跑通 main → 候选 | 候选胜 / 负 / 平 | 缺图 | 美观 0–4 | 符合度 0–4 | 未通过原因 |
|---|---|---|---|---|---|---|
| 常规 | 20 → 19 | 12 / 6 / 1 | 1 | 3.37 → 3.51 | 3.72 → 3.70 | 跑通数减少 |
| 低 | 16 → 20 | 7 / 8 / 1 | 4 | 3.33 → 3.17 | 3.44 → 3.54 | 负多于胜 |

每档各 20 题，所有均分从配对完整的原票求得。常规组 U03 把只支持部分关系的 `through=` 用到 `expect("in_frame", ...)`，整题失败。低思考 main 的 U01、U03、U15、U16 把 `#copper`、`#walnut` 写成颜色值。四题均单列，不给候选记胜。排除这四题，低思考组两侧都是 16/16。修法子集仍然不接受这种字面量。

## 证据边界

- [预注册](protocol.md)锁定了每档胜数不少于负数、首次跑通率不能下降的双门槛。封存 20 题，8 个建筑、6 个动画、6 个其他。机械题 U05 也要求运动，按七帧处理。两档用相同题文。每档每侧 5 位新作者，每人独立交 4 个纯文本脚本，只读对应指南。生成后冻结，未补稿。
- 6 位独立 Agent 按档各 3 人，每题随机左右，每位查看 117 或 108 张 768 像素 PNG。总计 225 张不同的 U 成图。3 人多数决定胜负，三向分歧算平。能生成全部要求的图即记跑通。检查警告和成图质量另计。票中 L/R 以各题 new_side 为准。可见串按 U.tsv 或 T.tsv 的最后一列逐项解读。
- 按原封存分类，常规组建筑 5 胜 3 负，动画 2 胜 3 负 1 缺。低思考建筑 3 胜 3 负 1 平 1 缺，动画 2 胜 2 负 2 缺。把 U05 也算进七帧题，两档共 5 胜 6 负 3 缺。U18 两档 6 票均选 main，连杆、销轴与边框的层次是主要差别。低思考 U05 的候选滑块第 16 帧起伸出导轨。
- 常规组两对作者包揽 U05–12 八胜。两档共同完整的 16 题中 10 题胜方改变。35 个完整配对、105 张有效票的候选位置为左 53、右 52，实际选左 39、右 57、平 9。合在一起两侧美观均为 352/105。作者、题目、评委和位置会影响偏好，不能把分数归因于单个功能。
- 文本计数见 usage.tsv。常规候选只有一位作者在四题显式标记 must_see，关系检查只见于 U03，低思考候选中四道颜色简写出自同一作者。两档均未发现显式 tint=。本轮不能证明未使用功能的收益。
- [T 组复查](diagnostics.md)中，14 题只替换布景材质，同稿 8 胜 0 负 6 平，对第一轮之前的旧版 9 胜 4 负 1 平。T16 单列。两处示例换名后，布景使用光瓷的份数从 3/20 到 2/20，证据不足。第四轮原评分不变。
- [构建与兼容性](builds.md)列出 SHA、二进制摘要、试合树和三组取景例外。测试候选 64/67 完全一致，其余三组固定画幅后也能恢复。当前草稿 67/67 PNG 逐字节一致，和 #73 试合无冲突。参数检查见 argument-proof.tsv。[未纳入项](omissions.md)逐项列出原因与缺口。

【更新】封存后主线更新到 c37b3588。按该版本重新取样，再叠加 #75 的六个文件，67/67 组 PNG 仍逐字节一致。该复核只覆盖兼容性，盲评基线仍为 ad525418。详见 [新主线对照](compat/combined.tsv) 和 [构建说明](builds.md)。

## 复核

运行 `python3 check_scores.py` 可重新汇总选票。original-ballots.tar.gz 保留 12 位评审各自的任务顺序、原始九列票和左右键。packet-files.tsv 按题、帧和盲评人记录 PNG 哈希。盲评用未压缩展示的原尺寸 PNG。实验归档只保存脚本和哈希，原 PNG 随离线报告提供。

在本目录解开 U-inputs.tar.gz、compat-inputs.tar.gz 和 diagnostic-inputs.tar.gz，给相应版本的 CLI 可执行权限，并安装 Pillow。下列命令可在隔离工作目录检查脚本或重新渲染。请给每个 CLI 指向实际文件的路径。T 诊断使用第四轮归档的两份程序。U 使用第五轮收缩前的两份程序。

```sh
python3 diag/prepare.py
python3 usage5.py
python3 replay.py U ./old/neoblender old output --only U04
python3 replay.py U ./new/neoblender new output --only U04
python3 replay.py diagnostic ./round4/neoblender matte output --only T06
python3 replay.py compat ./retained/neoblender retained output
python3 argcheck.py
```

argcheck.py 读取 old/neoblender 和 retained/neoblender。render.py 将设备固定为 CPU，外部进程通过文件锁串行，每次最多 2 个渲染线程。U 和 T 的可见结果以 PNG 和 RGB 哈希为准。重渲时间没有可比性。GitHub 附件到期后仍可按 builds.md 的提交和命令用 CI 构建。
