# R15 · 给集成线的取用说明

只在下一版独立工作树操作。候选分支 `explore/physics-r15-transmission` 从 `556902f7` 直接分出，未混入七笔、零曝光或审查脚本。取两笔即可，第一笔改变 Metal 波前的停采范围，第二笔只增加 `cfg(test)` 的 GPU 回归测试。保留原提交顺序。

| 提交 | 作用 |
|---|---|
| `87256bb79a3afaed4cc5c7b6e1ddff22986baf42` | 多层透射覆盖标记和自适应检查 |
| `d97613966dc6b37ad2f67b1f4fbffafd80f6fd4b` | 黑色分组缓冲、邻域、边界、压缩路径和其他分类器隔离 |

## 取回并核对

从下一版工作树运行。命令只取回目标分支，不切换当前分支。若使用离线包，将 `src=origin` 换成 `src=/绝对路径/r15/port/R15-candidate.bundle`，先运行 `git bundle verify "$src"`。离线包要求本地已有冻结提交。

```bash
set -eu
base=556902f7f6995a235da414600b6c153308e971a6
fix=87256bb79a3afaed4cc5c7b6e1ddff22986baf42
tip=d97613966dc6b37ad2f67b1f4fbffafd80f6fd4b
src=origin
git fetch --no-tags "$src" refs/heads/explore/physics-r15-transmission
test "$(git rev-parse FETCH_HEAD)" = "$tip"
test "$(git rev-parse "$tip^")" = "$fix"
test "$(git rev-parse "$fix^")" = "$base"
git diff --check "$base" "$tip"
git diff --stat "$base" "$tip"
```

[离线 Git 包](port/R15-candidate.bundle) 的 SHA-256 为 `ea8071a470ead2657771f17355996cb52b9a9ff469c9d45e2f494affd1545466`。

## 叠到下一版

仅在专用的下一版分支执行，沿用上面的变量。下面是 DK 在本台 Studio 的身份命令。其他机器按当地提交身份规则执行同一条 `git cherry-pick`。

```bash
branch=$(git symbolic-ref --short HEAD)
case "$branch" in
  dev|main|explore/renderer-integrated|explore/physics-audit|explore/physics-r15-transmission) exit 1 ;;
esac
test -z "$(git status --porcelain)"
git merge-base --is-ancestor "$base" HEAD
git diff "$base" "$tip" | git apply --check -
act-as nzmax git cherry-pick -x "$fix" "$tip"
git diff --check HEAD~2 HEAD
```

- 七笔终点 `e26e840a` 和零曝光终点 `02a2322e` 都已在临时索引验证双向顺序。七笔加零曝光再加 R15 的完整树为 `a18b1e9cb4fb299a9161499c7f8f576eb6ab4072`，仅限这些提交且无其他改动。
- 叠加版已实跑八组降噪前的暗区及一组成片。若决定暂缓 `e89f5b49`，其余六笔和零曝光也能双向应用，该组合只验了树。R15 不靠出口权重补亮，不要求接受该笔。
- 推荐保留 320 的主对照。还需在下一版实际启用的渲染路径上复核，尤其要看右缘和倒影。保护仅针对普通自适应 Metal 波前，其他内核与专用试探流程不在这次实测范围。不要把本轮局部结论写入冻结版成绩。

[测试范围和限制](REPORT.md) · [完整树的双向检查](evidence/apply-check.json) · [执行与复核](REPRODUCE.md)
