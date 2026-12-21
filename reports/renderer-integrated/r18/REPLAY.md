# R18 私有索引复核

在集成工作树下执行 `../.nb-venv/bin/python3 ../../neoblender-renderer/integrated/r18/replay18.py`。脚本仅在 `.integrate/rr18` 创建临时索引。以 [base.txt](base.txt) 为起点，将 [seed-overlay.patch](series/seed-overlay.patch) 写进临时索引，再按 [local.csv](local.csv) 的父子关系逐笔重放。[replay.csv](replay.csv) 校验每个候选的 bench、crates 子树。源码树号用来标识实验，不表示已合入默认代码的提交。

首段覆盖 R17 已有隔离候选与 R18 前 15 项。其后分为早期导出实验和三线组合，其中 `candidate` 的路径如下。

```text
seeds → generic → emitter → cameraNew → texGuard → mixedAO → bands
→ noisy → depth → hard → safeHard → hardBox → hardSky → hardQuad
→ hardCache → unified → candidate
```

每一阶段的原始补丁见 [series](series/)。分支来源见 [changes.csv](changes.csv)、[late.csv](late.csv)。R17 的 ABAB 专项按单独基线运行，详见 [ABAB](ABAB.md)。对比时按 tree、程序 SHA、票号、控制项、种子和参考图散列匹配。图像及本机完整收据在共享的 integrated/r18/evidence 下。Git 只存小型记录与可复核的代码。不得使用已归档的启动参数重放故障票。

## 不启动渲染的复算

在本机共享的 `integrated/r18` 或仓库的 `reports/renderer-integrated/r18` 目录执行 `python3 -B audit_packet18.py`。仅依赖标准库。检查收据对应关系、留存文件的摘要、逐种子质量门槛、热帧中位数、测试收据和十四行汇总。只检查现存归档，无法从已释放的原始缓冲重新计算图像误差。较大的原图、部分运行日志和不必要的导出细节仅在本机保存。Git 保留 200% 检查图和主要诊断明细。执行 `verify18.py`、`temporal18.py` 等采集目录复核脚本则需要共享目录的全套本地材料。R18 共重放 35 棵隔离树的 70 个源码目录。
