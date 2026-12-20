# R5 移植复测

测试提交 `8c86bd9ef915`，物理档，单独编译探针，复用统一验收的冻结 Cycles 参考。见 [manifest](manifest.json) 和 [总表](summary.csv)。

| 检查 | 达标 |
|---|---:|
| [物理](checks.csv) | 45 / 45 |
| [小灯](needle.csv) | 6 / 6 |
| [Cycles 均值](cycles.csv) | 9 / 9 |
| [Cycles 空间误差](cycles.csv) | 7 / 9 |

`port2` 为 26.3348%，`port60` 为 6.7468%，两者的空间误差上限都是 5%。此前的 `84d330b` 同样有这两个未通过的场景。保留验收程序退出码 1。另见 [能量明细](energy.csv)。本页对应刚完成五个提交移植的版本。后续四层图像的测试版本由整帧报告单列。

```sh
python3 -u target/r3/audit-tools/bench/physics/accept.py --repo . --ref 8c86bd9 --profile physics --cycles-from target/audit2 --out target/r3/audit5
```

以上是本机已执行的命令。运行前在独立目录中准备物理线的 bench/physics 验收器和参考缓存，将其 lock.sh 接到本工作树的 bench/layers/lock.sh。换用一个新的输出目录。
