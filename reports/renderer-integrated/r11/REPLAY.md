# 复算入口与版本边界

原始目录为 `neoblender-renderer/integrated/r11/`，操作目录为 `.worktrees/nb-integrated-r4/`。共享目录保留原始散列及图像，仓库快照精简了路径。所有复算使用各自的原始输入。不要把当前 HEAD 输出追加到旧版目录，也不要在别的轮次复用本轮持锁标记。

**重放限制**　脚本记录了当时运行的命令，禁止按原顺序整套重放。新批次先排除[异常清单](INCIDENTS.md)中已停用的场景配置和雾中限幅，重建带 R7 的程序，按场景重新申请 FIFO。排队时间与持锁时间分开计算，单次持锁上限为 570 秒。

## 已完成的计时

- [版本](revision.txt)、[输入](profiles.csv)、[程序](executables.sha256)、[浮点探针](probes.sha256)与[原场景设置](saved-controls.json)定义本轮快照。探针只输出显示变换前的 RGB，原始计时程序不含探针。计时者和参考者都直接检查源文件。检查器在正式测量中排除外部 Blender、FFmpeg、渲染进程、错误、驱动重试和回退。
- 客户端用 [fifo11.sh](replay/fifo11.sh) 在后台逐票调用共享脚本的 `--run`，通过 `kill -0` 等待进程结束。持锁端 [start11.sh](replay/start11.sh) 和 [run11.py](replay/run11.py) 用祖先进程、锁文件和持锁时长核验所有子任务。正式测量包含同场景的多档、参考和浮点回放。可用的短余量安排无分专项。截止时间只用于停止录入新工作，排队不消耗持锁预算。
- 真实场景的 [Cycles 分组](replay/cycles11.py) 和 [补组](replay/finish11.py) 分别用于首次采集和个别受干扰参考的替换。实际顺序以 [排队日志](queue.log)、每张票的 batch 日志和 [排除清单](INCIDENTS.md) 为准。启动脚本保留最后一次的分档选择与停机条件。最初的 Classroom 64、96 和新档使用同一引擎文件。原始二进制及探针版本在本批所有票中保持一致。
- [产品参考分组](replay/reference11.py)、[分组执行器](replay/worker11.py) 及 [产品分档与回放](replay/product11.py) 同样核对输入与实际控制。标准质量模式明确要求准确预滤。香水另有 [显示区域统计](perfume/evaluate.py)、[亮点定位](perfume/spots.py) 和 [按原场景重新显影](perfume/check-replay.sh)。
- [线性检查](replay/energy11.py) 读取同样的限幅、光泽过滤和六类反弹深度。CPU 复算脚本 [score11.sh](replay/score11.sh) 按输入重查、显示评分、独立参考、线性与时序门、统计和成本分解的顺序执行。需要本地未裁剪图像、原始浮点缓冲和 [独立双流](independent/README.md)。主表仅统计完整配对，任何缺项都不给八项总分。

## 接入 R7

四笔移植以 [原始顺序](post-r7/queue.txt) 落在本轮冻结之后。对照仅使用未计时图、同一参考图和同样的配置。所有新输出保存在 post-r7，不能替换前面的任何计时和认证栏。未进行远端渲染。下一轮从新端点重建并从头计时。

接入后先在独立输出目录构建并确认探针匹配新提交。R7 的 [FIFO 检查](replay/confirm7-11.py)、[双档物理检查](replay/r7gate11.py)、[场景检查](replay/smoke7-11.py)、[短样本 Cycles 对照](replay/cycle-check7-11.py) 和 [图像复核](post-r7/verify.py) 都不回填正式成绩。对照测试也必须先取锁。旧版摄像机、纹理和几何捕获只读，R7 通过克隆的场景读取本轮 Blender 记录的控制项。二次补入的场景设置和原始捕获分别记录散列。
