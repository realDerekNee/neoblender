from pathlib import Path
import re
import lane13 as l
lines=['# 快照与冲突处理','',
'R13 从 a36301c4 开始。保留 R7、R8 和 packet_shift / flat_lights 分离修复。38 个基准提交含六个审查移植均可从 d4b69a44 追溯，见[逐笔验证](port-check.csv)。',
'',
'按规定顺序获取八条线，共 161 条候选记录。每条线用 git merge-tree 独立预演到冻结版，结果见[原始输出](previews.txt)和[候选清单](candidates.csv)。下面的冲突是预演发现的文件级分歧。未对所有候选逐笔做十项前后对照，没有把这些线头整体合入，也没有把未验证的改动设为默认。实际接入采用选择性移植，没有未解决的索引冲突。','',
'## 实际接入','',
'- fc23a40c 启用可选 bench-linear，拾取最后一个完整热帧。d4b69a44 补齐真实场景两端的读回，不在计时器里写图。默认构建不启用。','- 384096c2 从 40cff558 取实例追踪和节点实现，单独 feature huge-scenes。主引擎保留集成版 shader 参数布局。实例路径保留自己的 Metal 模板，避免共用不兼容的字段偏移。仅向同一 crate 开放缓冲构建、Metal 设备和缓存散列。','- Blender 桥接从源线的 production 目录隔离到 bench/huge/bridge，补齐 first_frame 的批处理几何和 92a4d9f2 的材质入口。原 production 流程继续负责 Monster、Classroom。单层示例改从源文件编译，不依赖不存在的预编译库。','- 速度试验只在本轮基准进程设置 NB_CORE_TRACE、自适应和邻域采样。未更改用户渲染默认值，联合预滤仍关。','',
'## 逐线预演','', '| 输入 | 头 | 候选 | 冲突文件 | 实际处理 |','|---|---|---:|---:|---|']
blocks=[]
for name,sha,n in (x.split() for x in (l.o/'refs.txt').read_text().splitlines()):
 part=(l.o/'previews.txt').read_text().split(name+' '+sha+' ',1)[1]
 part=re.split(r'\n(?:explore/[^ ]+|render-studio) [a-f0-9]{40} [01]\n',part)[0]
 conflicts=re.findall(r'CONFLICT .*? in (.+)',part)
 action='无增量' if n=='0' else '仅接实例路径，默认关闭' if name.endswith('huge-scenes') else '保留当前实现，候选待十项验证'
 lines.append(f'| {name} | {sha[:8]} | {n} | {len(conflicts)} | {action} |')
 for f in conflicts:
    why='保留冻结版。缺少逐提交的全场景回归。'
    if f.endswith('metal_pt.metal'):why='保留 R8 通用灯光和光泽代码，实例后端只编译独立模板。'
    elif f.endswith('metal_pt.rs'):why='保留原参数打包与路径位，设备和散列表辅助函数仅向模块开放。'
    elif f.endswith('pathtracer.rs') or '/pathtracer/' in f:why='保留 R7 方向性模型、R8 终止规则和原生严格档。'
    elif f.startswith('bench/huge/'):why='以选择性移植版本为准，生产桥接导入保留隔离路径。'
    elif '/huge' in f:why='采用实例模块，入口由 huge-scenes 控制，管线使用私有模板。'
    elif f.startswith('bench/production/') or f.startswith('neoblender_bridge/'):why='保留集成版生产导出器。实例需要的依赖单列，避免覆盖默认材质语义。'
    elif f.endswith('Cargo.toml'):why='只增加可选依赖和示例的 feature 条件，默认依赖不启用实例模块。'
    elif f.endswith('production.rs'):why='保留场景控制和新加的可选线性读回。'
    elif f.endswith('_tests.rs'):why='保留已有物理检验和雾中挂起禁用清单。'
    blocks.append(f'| {name} | {f} | {why} |')
lines+=['','共 '+str(len(blocks))+' 条文件级冲突记录，同文件与不同线的冲突单列。','','| 线 | 文件 | 处理 |','|---|---|---|',*blocks]
(l.o/'CONFLICTS.md').write_text('\n'.join(lines)+'\n')
print(len(blocks))
