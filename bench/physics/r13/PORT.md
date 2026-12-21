# 下一版取用

推荐取到 `02a2322e`。正式审查对象是前七笔 `e26e840a`。最后一笔只移动重复采样检查，在独立对照里核验。冻结成绩不含这些修改。

## 取回提交

在下一版的独立工作树中运行。命令先检查基底，再从审查分支提取两个 Git 包，不会切换当前分支。已在 Studio 上拿到离线包时，也可直接把 `port` 设为解压出的 `r13/ports` 绝对路径，跳过下载段。

```bash
set -eu
base=556902f7f6995a235da414600b6c153308e971a6
seven=e26e840a11b218a58f54018e180b7b4fcf157e05
guard=02a2322edca814db2dafd575682478d4c989eee7
git cat-file -e "$base^{commit}"

# 下载段
git fetch --no-tags origin refs/heads/explore/physics-audit
report=$(git rev-parse FETCH_HEAD)
mkdir -p .worktrees
port=$(mktemp -d "$PWD/.worktrees/r13-port.XXXXXX")
for p in seven zero-guard; do
  git show "$report:bench/physics/r13/ports/$p.bundle" > "$port/$p.bundle"
done

# 两个包有前后依赖
(
  cd "$port"
  printf '%s  %s\n' \
    806df9ef35f12e33c75cc90209132083b9015ace88b5382da73ea24e6f578e7c seven.bundle \
    4f5da277ab1ac7ad7ecb67e323f7e0a868cc82172e3a93b1a72dc4efcacb2026 zero-guard.bundle | shasum -a 256 -c -
)
git bundle verify "$port/seven.bundle"
git fetch --no-tags "$port/seven.bundle" refs/heads/audit/physics-r13-seven
test "$(git rev-parse FETCH_HEAD)" = "$seven"
test "$(git rev-list --count "$base..$seven")" = 7
git bundle verify "$port/zero-guard.bundle"
git fetch --no-tags "$port/zero-guard.bundle" refs/heads/audit/physics-r13-zero-guard
test "$(git rev-parse FETCH_HEAD)" = "$guard"
test "$(git rev-parse "$guard^")" = "$seven"
git log --oneline --reverse "$base..$guard"
```

## 在独立工作树接入

以下两种用法选一种。都不需要将物理审查分支合入集成线。不要再次叠加原始五笔、首帧补丁或旧的零曝光修补。

**从冻结版另开候选**，直接使用包内的提交。只复验原七笔时把最后一个参数换成 `"$seven"`。

```bash
test -z "$(git status --porcelain --untracked-files=no)"
git switch -c audit/next-r13 "$guard"
```

**保留冻结说明的下一版分支**，在 `9c420492` 上另开候选再依序摘取。这里的身份前缀用于由 DK 发起的这台共享 Mac 的操作。已对两个基底用临时索引分别应用八笔，逐步核过下面四个路径。其他基底须先检查新增差异。

```bash
test -z "$(git status --porcelain --untracked-files=no)"
git switch -c audit/next-r13-with-notes 9c420492b083898ca3bb06f63045cc226bc0a559
act-as nzmax git cherry-pick "$base..$seven"
git diff --exit-code "$seven" HEAD -- crates bench/production Cargo.toml Cargo.lock
act-as nzmax git cherry-pick "$guard"
git diff --exit-code "$guard" HEAD -- crates bench/production Cargo.toml Cargo.lock
```

## 对照表

| 顺序 | 包内提交 | 来源 | 修改 |
|---|---|---|---|
| 1 | `a993c29e` | `ef3aa97d` | 法线贴图背光边界 |
| 2 | `e89f5b49` | `a28834e1` | 无间接钳制的光滑玻璃出口延后轮盘赌 |
| 3 | `61e2b953` | `80946530` | 灯形、原图网格与凹凸微分 |
| 4 | `0b6148a9` | `35466ba1` | 嵌套凹凸蓝通道 |
| 5 | `74eded51` | `5603fd1e` | 首击次表面直射光配对 |
| 6 | `106807c4` | `e8c77394` 对应的集成补丁 | 胶片线性曝光系数 |
| 7 | `e26e840a` | `acf0ff2e..ae4b13f9` 的 materials.py | 颜色直连浮点输入取亮度 |
| 附加 | `02a2322e` | 独立保护 | 多块累加先验原始样本是否重复，再乘曝光系数 |

来源树、文件清单和两项首帧补丁的 SHA-256 见[来源核对](measurements/source.json)。[七笔包](ports/seven.bundle)以冻结提交为前提，[零曝光保护包](ports/zero-guard.bundle)以七笔为前提。只复制短哈希到另一台机器不能取回包内对象。
