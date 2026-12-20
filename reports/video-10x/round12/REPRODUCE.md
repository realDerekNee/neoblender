# 第十二轮复核

## 不用 GPU 重算交付成绩

从带 Git 历史的仓库根目录执行。所需像素都已提交，评分不会调用渲染器。请使用能解析 `5daa2a5` 的完整历史。评分器会用 `git show` 核对实测内核，允许工作目录已前进到物理移植版。

```sh
p=reports/video-10x/round12
(cd "$p" && shasum -a 256 -c SHA256SUMS)
mkdir -p .experiment/r12
python3 "$p/test_protocol.py"
python3 "$p/verify_p9.py"
python3 "$p/codec_check.py" --verify
python3 "$p/audit12.py" --verify
python3 "$p/score12.py" --verify attic cone
python3 "$p/partial12.py" --verify
```

本机 macOS 27.0.1、Rust 1.96.0、FFmpeg 9.0.2、Python 3.11.13、NumPy 2.4.6、SciPy 1.17.1、Pillow 13.0.0。使用 x264 的单独灵敏度试验要求相同编解码环境。视平台和数学库可能有浮点尾差。使用本机虚拟环境时把上面的 `python3` 换为 `.experiment/venv/bin/python`。

- [协议测试](test_protocol.py)覆盖漏合批、失败后从头重启、仅尾帧末列变黑、异常释放后冷却，以及在共享 FIFO 申请一张新票、异常退出后交还。测试用模拟队列和临时文件，不接触公共锁。
- [P9](verify_p9.py)重读每个压缩包的 17 帧原始 RGBA，重算动态区、PSNR 与时间残差，检查每一帧确实同时存在拒绝与借用。各阶段的候选分别对本阶段的 256 spp 参考。半径 0 的数据也是同一稀疏估计器。
- [编解码试验](codec_check.py)只用 F234，演示极小的源差异可能如何被放大。[独立预检回放](audit12.py)从 42 份私有渲染像素恢复三条片七处判定，复核中央 MAE 差及单测锁时长。它不修改预注册的交付判定。
- [连续成片验收](score12.py)核验渲染器和脚本指纹、交接、失败记录、组内帧号、240 个源哈希、视频及完整镜头各 20 张参考的摘要，再用 [第九轮评分函数](../round9/grade9.py) 解码左右两条完整流，分别计算主组、追加组与三个中央机位。`*-64.mp4` 是普通逐帧，`attic.mp4`、`cone.mp4` 和 `cloister.mp4` 是实际交付。每条均 240 帧。回廊只有 8 张合格参考，使用 [部分样本复核](partial12.py) 单独核验收据、真值摘要、所有连续帧和已取得的样本，不计算完整验收。`*-comparison.mp4`、`*-slow.mp4` 是二次编码的演示视频，不参与评分。
- [并排程序](reel12.py)的原尺寸裁切坐标、三段慢放起点及最大帧间差异位置写入 [crops.json](crops.json)。四分之一速由同帧重复四次生成。下方亮度差条取相同位置并放大 8 倍。

## 冻结版本与移植版本分开

[预注册](PLAN.md)与[最初指纹](freeze-initial.json)在 `c70d197` 封存。主试验的 `film` 来自 `5daa2a5`，二进制 SHA-256 是 `30eb837b5be4c28f543ec7963038922b370dd09e62bdd2c437f9f4662097c341`。对照和候选共用同一程序，区别为 `NB_ANIM_ORDERED_PACKET=1` 或 `4`。没有使用审查移植后的速度或质量替换冻结结果。两版都保留原版 64 spp 与 #38 的计数和稀疏复核。这里的基线是同一构建里未启用优化的逐帧分支，并未额外计时一个独立开发分支二进制。

[素材和许可](PLAN.md)给出三份 CC BY 署名和改编方式。[输入清单](inputs.json)记录原件、生成结果和镜头。仅在独立空目录复现时，用 [导出脚本](export12.sh) 从本机 Blender 提取几何，再用 [转换脚本](inputs12.py) 生成动画输入。二进制用 `cargo build --offline --locked --release -p neoblender-cli --example film --example visibility_probe`。旧的 [整片入口](run12.py) 只供审阅预注册流程。共享机器必须按[后续交接要求](HANDOFF.md)分开测量，不能直接用早期脚本长时间持锁。已完成的实验目录不可混入新像素。

## 共享机器上的测试

本机唯一 GPU 入口为 `/Users/dereknee/Documents/flowith/neoblender-renderer/tools/gpu_lock.py` 的 `with gpu_lock(task)`。第十、十一、十二轮的旧抢锁代码均已删除。缺少公共工具时不会降级为自行争锁。第十二轮每次测量经 [single12.py](single12.py) 单独排队，超时 540 秒，每次结束后至少等 31 秒才重新到队尾取票。用 `/Users/dereknee/Documents/flowith/neoblender-renderer/tools/gpu-lock.sh --status` 查看队列。锁的发布与清理由公共工具负责。只在排到本进程时打开文件核验 flock。历史脚本中涉及旧锁的原始摘要由 Git 只读核对，第十轮取 `b429bf3`、第十一轮取 `c97dcf7`、本轮取 `b6fda92`。不会执行旧锁实现。

[中断恢复](resume12.py)仅适用于当时本机的组收据。原版从 F220 重启，F220 和 F221 的第一次结果丢弃，未复用未编码的前缀。`*.json` 保存各臂完整任务及重试，`*-lock.json` 是持锁记录，回廊另有分次明细。`*-result.csv` 的 `speed` 对原版扣除未交付帧的进程，`both` 保留双方全部时间。两者均计入成功进程内的重试。排队、编译、独立诊断和 256 spp 真值都不算交付时间。独占限于遵守同一协议的任务。没有交叉随机化、重复整片或测热稳态，不能对很小的速度差作显著性推断。


## 物理移植后

在 `433cac7` 构建了 film 和 visibility_probe。物理档的 CPU 专项与时域单测命令在 [port-cpu.log](port-cpu.log)。[移植测试入口](port12.py)先离线构建测试二进制，再按测试套件分别调用公共 FIFO，拿到一张票只运行一次测试程序。默认套件 `python3 "$p/port12.py" default`，物理套件 `python3 "$p/port12.py" physics`。测试在独立进程设置 `NB_PHYSICS_REFERENCE=1`，要求日志确有两种景深设置的 CPU 与 GPU 误差，不能在无 GPU 静默跳过时记作成功。本轮本地没有可供 xcrun 使用的独立 Metal 离线编译工具，未另外下载组件。Rust 示例编译成功不单独证明着色器经过运行验证。
