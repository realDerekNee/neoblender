# 第二轮复现与核查

从仓库根目录操作。依赖和运行边界见 [对拍说明](../README.md)。所有渲染按本机共享锁排队，连续渲染完成后即释放，评分和删减选择都在锁外进行。释放后本工作树至少等待 30 秒。无需再套同名锁。使用新的输出目录或原始产物副本，勿覆盖首轮场景。

## 检出与构建

首轮最终渲染器为 `5c33995`，对应探针 `split`。第二轮冻结版本是 `b4cc224`，对应 `shortgap`。三个中间版本用于分离材质和自相交的影响。以下命令串行使用当前工作树下的临时构建目录，依赖来自本地 Cargo 缓存。

```sh
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER="$(xcrun -f clang)"
export CARGO_TARGET_DIR="$PWD/.audit/target"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_OPT_LEVEL=2
python3 bench/fuzz/test_fuzz.py
NB_PHYSICS_REFERENCE=1 cargo test --offline --release -p neoblender-render --lib -- --include-ignored physics_ microfacet:: envmap:: sampler:: mesh_emitter_uses_alpha_coverage_once
python3 bench/fuzz/probe.py before 90dd5dd
python3 bench/fuzz/probe.py split 5c33995 --sss
python3 bench/fuzz/probe.py layers 993a724 --sss
python3 bench/fuzz/probe.py recovered f148b1a --sss
python3 bench/fuzz/probe.py balanced a3143ca --sss
python3 bench/fuzz/probe.py shortgap b4cc224 --sss
```

## 最小回归集

[28 个固定回归配方](regressions.json) 含首轮原图、清漆独立界面、理想玻璃、方向性金属、短反弹的米与毫米对照，以及自动缩减后已修复的案例。最后一个探针必须逐项同时通过能量和空间门槛。未修复的最小场景保留在 [全部七个缩减结果](minimal.json)，其中不满足回归门槛的例子仍计入总报告。

```sh
python3 bench/fuzz/regress2.py .audit/new-regressions --probes split shortgap
```

## 从零生成新一批

本组不依赖首轮归档。场景索引从 0 连续到 11,999。每个候选固定为不受定向模板约束的自由组合，保留随机镜头、单位、几何、材质、光源与世界。按场景种子和索引重建所有输入。两版都用带次表面入口的探针。另选种子 7124803 做 512 个独立场景的高采样验证，与主筛、原验证组和难例复测分开统计。

```sh
python3 -u bench/fuzz/paired.py .audit/rnd2/open --seed 20261220 --studio --sss --count 12000 --batch 3000 --width 16 --spp 64 --probes split shortgap
python3 -u bench/fuzz/paired.py .audit/rnd2/independent --seed 7124803 --studio --sss --count 512 --batch 512 --width 16 --spp 1024 --probes split shortgap
python3 bench/fuzz/review2.py .audit/rnd2 .audit/rnd2/review --only open independent
```

## 复用首轮 Cycles 参考图

上文的 `.audit` 可以是首轮原始输出，或首轮归档解压后的目录。若使用后者，把下列 `--source .audit` 和 `cohort.py` 的来源参数改成解压路径，再把 `--common` 改成该目录下的 `common-split`。前者需要物理审查线生成的 `.audit/r2/cycles/physics`。移植包从 [PORTS.md](PORTS.md) 导入，构建过程不修改当前检出的源码。

```sh
git bundle verify bench/fuzz/r2/ports.bundle
git fetch ./bench/fuzz/r2/ports.bundle 'refs/fuzz-ports/r1/*:refs/fuzz-ports/r1/*'
python3 bench/fuzz/portcheck.py build
python3 -u bench/fuzz/calibrate.py .audit/rnd2 --source .audit --probes layers recovered balanced shortgap --hold --common .audit/r2 --ports
python3 -u bench/fuzz/cohort.py replay .audit .audit/rnd2/previous shortgap --batch 5
python3 -u bench/fuzz/cohort.py followup .audit .audit/rnd2/followup shortgap --reduced .audit/rnd2/reduced
python3 -u bench/fuzz/closeup.py .audit/rnd2 --probes balanced shortgap
python3 -u bench/fuzz/retest2.py .audit/rnd2 .audit/rnd2/review --coat --facet
python3 -u bench/fuzz/glass_paths.py .audit/rnd2 .audit/rnd2/review
python3 -u bench/fuzz/flux.py .audit/rnd2 .audit/rnd2/review
python3 -u bench/fuzz/flux.py .audit/rnd2 .audit/rnd2/review --cpu
```

- 复用前重新展开原配方，逐项比对旧计划、种子、HDRI 文件名和字节。允许改变绝对目录。导入旧浮点图时优先用只读用途的硬链接，原图不改写。Neo 重新渲染，旧版与新版均用相同 Cycles 参考。
- 对原可比自由组合中待复采的 2,874 个场景，按名称排序后用随机种子 1907 无放回抽取 384 个，双端均升到每种子 1,024 样本。另给同一群体的全部 92 个双端黑图制作仅关闭世界雾的对照。两项都不替换主统计的原始行。
- 7 个代表问题的删减只用旧版的失败签名来选场景。每个配方最多 9 个可删特征，在规定操作下穷举，图幅固定 16 × 16，每种子 1,024 样本。判定条件见 [缩减说明](../README.md)。组合两个方向的半差仅用于诊断，绝不放宽验收门槛。
- 完成两批主筛再运行 `retest2.py`。从两批自由组合中提取任一端单边黑图、旧版通过而新版失败或任一版有强偏差的场景。保留原始索引，前缀区分场景种子，按每种子 1,024 样本重渲染 Cycles 和两个 Neo 版本。复测不会覆盖原始通过率。`--coat` 对开清漆失败、关清漆通过的配对另作高采样复测，已经有 16,384 样本复测的场景加到 65,536，其余加到 16,384。另将独立验证中退步的清漆场景 431 提高到 8,192，每个对照单独改变清漆、透明度、底层粗糙度或世界雾。
- `closeup.py` 在等价物理尺度下改变表示单位，并复查单种子亮点、狭窄高光和粗玻璃。复查图像不混入原始分母。

## 只读复算

解压本轮证据至空目录。`main-evidence.zip` 含两批主筛、两个验证组、共同集、移植包对照与材料诊断。只用主包时跳过下列带 `retest2.py`、`residuals.py` 和 `flux_plot.py` 的三条补充复验命令。下面假设解压目录为 `.audit/unpacked-r2` 并已导入十个移植引用。第一条会验证归档中的 SHA-256 清单、每一张图的设备与采样设置、输入及原始评分。命令不会启动渲染。报告另写到 `.audit/review-r2`。验收脚本若仍有图像超标，最后一条按原口径返回 1。

```sh
python3 bench/fuzz/review2.py .audit/unpacked-r2 .audit/review-r2
python3 bench/fuzz/closeup.py .audit/unpacked-r2 --check --probes balanced shortgap
python3 bench/fuzz/regress2.py .audit/unpacked-r2 --replay
python3 bench/fuzz/retest2.py .audit/unpacked-r2 .audit/review-r2 --check --coat --facet
python3 bench/fuzz/glass_paths.py .audit/unpacked-r2 .audit/review-r2 --check
python3 bench/fuzz/flux.py .audit/unpacked-r2 .audit/review-r2 --check
python3 bench/fuzz/flux.py .audit/unpacked-r2 .audit/review-r2 --cpu --check
python3 bench/fuzz/breakdown.py .audit/review-r2
python3 bench/fuzz/residuals.py .audit/unpacked-r2 .audit/review-r2
python3 bench/fuzz/figures2.py .audit/unpacked-r2 .audit/review-r2
python3 bench/fuzz/flux_plot.py .audit/review-r2
python3 bench/physics/accept.py --score --out .audit/review-r2/common
```

`review2.py --only` 可只重算指定分组。每个分组的 `draws.csv` 提供原始场景索引、分片、材质与灯等输入特征，`triage.csv` 记录所有失败，`breakdown.csv` 区分原通过、原失败、挽回和退步的数量。黑图的相对误差没有定义，保留在总数之内。

在 512 个高采样独立场景里用中间版筛出十个玻璃难例，`glass_paths.py` 保留原场景、仅移除凸体背向相机中心的面、仅将粗糙度改为 0.24，分别渲染。另对粗糙度 0.94 的 18 个平面半球实验只翻转法线，检查从高折射率一侧出发时的反射和透射。开口模型的多次反弹也随拓扑改变，因此删除背面实验只能定位依赖，不能直接充当玻璃模型的定量证明。

`residuals.csv` 含独立组与两批定向复测在高采样下的所有失败，按优先级、NRMSE 排序。0 为单边黑图，1 为旧版通过而新版有强偏差，2 为其余强偏差，3 为需要继续复采，4 为两边全黑。材质和几何列用于后续实验分组，单凭这些标签无法判断根因。不同抽样方式按 `panel` 分列，禁止相加推算通过率。


`flux.py` 在折射率 1.5、粗糙度 0.94 的无色玻璃下，用 32 个等投影立体角的余弦节点分别测两侧透射。只反转平面绕序，保持遮罩、白色环境和相机位置不变。每个节点 12×12 像素、2,000 mm 长焦、每种子 1,024 样本。对方向分布另外用 256 × 512 微表面法线的中点求积，分别积出单次散射的 R 和 T，用 T / (R + T) 作为按入射方向独立归一的对照。汇总 `gap_pct` 为 100 × (η² × 出射侧平均透射率 / 入射侧平均透射率 − 1)。主包中两个三角形的扫描结果输出到 `diagonal/`，存在半幅异常，不用于判断模型互易性。补充复验用一片三角形覆盖视野后独立重做积分。此处只检查当前模型和此组参数，不对整个引擎作一般性判断。
