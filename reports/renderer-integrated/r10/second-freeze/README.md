# 第二次冻结的 Classroom 诊断

版本 b41908ad，票 13686，02:30:11 至 02:32:01。1080p，32 spp，种子 42。原文件直接和间接限幅 5.5 与 3，光泽过滤 1.2，反弹上限按总数、光泽、漫反射、透射、体积、透明依次为 8、3、2、6、1、8。

| 同票热态中位数 | 整帧 ms | 追踪 ms | 降噪 ms |
|---|---:|---:|---:|
| [标准 OIDN](production/classroom/neo_32.json) | 6303.494 | 5826.221 | 462.453 |
| [全幅联合预滤](production/classroom/neo_32joint.json) | 6028.031 | 5835.758 | 175.953 |

降噪少 286.500 ms，整帧少 275.463 ms。二者都用完整追踪，未开启早停邻域采样。随后 primary 独立消融进程发生 Metal Hang，整票提前结束。两档均无同版的 Cycles 计时和参考，不出分。错误见 [原始日志](profile/classroom/cost_primary.log)，该配置不再运行。

[计数器](depth/counts.csv)记录每样本 3.27199 次主路径查询，含相机与穿透，不能解释成 3.27 次漫反射。旧材质和可见性字段冲突见[逐项核对](../depth/aliases.csv)。修复后重新冻结，以上记录全部隔离。采集目录已从 target/production/classroom/int10 移至同级 int10b，保留原始路径字段。
