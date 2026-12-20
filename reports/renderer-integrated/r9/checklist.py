from pathlib import Path
import json,csv,re
o=Path(__file__).resolve().parent
def readtxt(s):
    p=o/s
    return p.read_text(errors='replace') if p.exists() else ''
def table(s):return list(csv.DictReader(readtxt(s).splitlines()))
def sheet(path,n):
    rows=table(path)
    if not rows:return '缺测'
    assert len(rows)==n and len({r['check'] for r in rows})==n
    return f"[{sum(r['passed']=='True' for r in rows)}/{n}]({path})"
lines=['| 设备 | R6 产品档 | 对应小灯 | R6 物理档 | 对应小灯 | 物理审查 R1 |','|---|---:|---:|---:|---:|']
for device in ['cpu','metal']:
    cells=[sheet(f'post-r6/{device}-{profile}-{group}.csv',n) for profile in ['product','physics'] for group,n in [('common',45),('needle',6)]]
    lines.append('| '+' | '.join([device.upper(),*cells,sheet(f'physics/{device}-reference.csv',45)])+' |')
lines+=['','上述通用测试使用审查线指定的标准输入，单列 R6 原生默认和物理档。它们不能代替每个 .blend 场景下的线性回放或速度测量。']
for m in ['video-denoise','video-10x','radius0']:
    path=f'physics/motion/{m}/summary.json'
    if not (o/path).exists():continue
    info=json.loads(readtxt(path))
    lines+=['',f"[{m}]({path}) 诊断序列有 {info['match']}/17 帧达到逐帧 PSNR 基线，相邻误差差分 RMS 为基线的 {info['ratio']:.3f} 倍，{'通过' if info['ok'] else '未通过'} 17 帧全过且 RMS 比不超过 1.10 的标准。"]
(o/'physical-status.md').write_text('\n'.join(lines)+'\n')
checks={r['test']:r for r in table('extra-status.csv')}
pending=[line.split()[1] for line in readtxt('../r8/extra-status.txt').splitlines() if line.startswith('PENDING ')]
assert len(pending)==6
t=json.loads(readtxt('tests.json'))
n=t['ignored']
lines=['# 第九轮回归与专项','',
'冻结版 4e38711e。未过滤的 [Cargo 工作区](workspace.log) 有 645 项通过、0 项失败、48 项按原项目默认忽略。额外逐个核对这 48 项，'
f"已通过 {n['PASS']} 项，有失败记录 {n['FAIL']} 项，缺测 {n['PENDING']} 项。[逐项证据](extra-status.csv)保留原测试全名、日志及复验结果。",'',
'工作区以 release、离线、禁用提前失败的方式执行，保留所有包和文档测试。测试线程数为 1，以免多个测试并行使用 Metal。','',
'## 上轮缓冲切换和六项遗留','',
'第八轮第 9 帧出现 11.610 dB 的非玻璃切换用例 gpu_matches_cpu_switching_slots_preserves_history 在本轮工作区通过，并且独立运行[第一次](switch-0.log)、[第二次](switch-1.log)、[第三次](switch-2.log)均通过。此结果不排除其他调度下的偶发性。','',
'| 上轮遗留用例 | 本轮原版 | 证据 |','|---|---|---|']
for k in pending:
    r=checks[k]
    log=(r['failed_in'] or r['passed_in']).split(' ')[0]
    lines.append(f"| `{k}` | {r['status']} | [{log}]({log}) |")
lines+=['','其中 SIMD 和 WASM 是原有 CPU 计时专项，按同样的独占要求执行，不能算作 Metal 渲染成绩。','',
'玻璃序列 core_animation_audit 的首轮在第 6 帧、direct=false 得到 53.2644 dB，原门槛严格大于 55 dB。原尺寸、运动、带历史的两种输出路径此前都为逐像素一致。此失败与非玻璃切换用例分开记录。[复验清单](anim/attempts.csv)保留每次的首个失败。','',
'## 其他回归','',
'CPU 独立阶段 [Python 245 项](py-pre2.log)通过，含集成用例 42 项。体积模块开关两种组合分别 [23/23](volume-clamp-0.log) 和 [23/23](volume-clamp-1.log)。[命令行和 Three.js](ci-local.log)检查含原生 bpy、GLB 和往返导出。']
if t.get('python'):
    s=readtxt('python-final.log')
    lines+=['',f"[含 Blender 的完整 Python 运行](python-final.log) 共记录 {t['python']} 项。各目录的首轮和复查有交集，不能累加。"]
if (o/'bridge.log').exists():
    lines+=['','[Blender 桥接](bridge.log)覆盖相机裁剪与可编辑布尔体。']
lines+=['','[物理与运动检查](physical-status.md) · [复现脚本](replay/README.md) · [原始事故](INCIDENT.md)']
(o/'TESTS.md').write_text('\n'.join(lines)+'\n')
