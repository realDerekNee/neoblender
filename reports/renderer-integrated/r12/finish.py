"""Reconcile test and FIFO records with the R12 score. Do not turn partial data into scores."""
from pathlib import Path
import csv,json,re,sys,math
p=Path(__file__).resolve().parent
z=p/'post-r8'
def table(path):
    return list(csv.DictReader((p/path).open())) if (p/path).exists() else []
def read(path):return (p/path).read_text(errors='replace') if (p/path).is_file() else ''
def count_tests(file):
    r=re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored;',read(file))
    if not r or 'TEST_TIMEOUT' in read(file):return None
    return dict(zip(('passed','failed','ignored'),map(sum,zip(*[list(map(int,v)) for v in r]))))
def stats(t):
    return f"{t['passed']} 通过，{t['failed']} 失败，{t['ignored']} 默认跳过" if t else '尚无完整结果'
def passed(path,n):
    rows=table(path)
    if len(rows)!=n:return '无完整记录'
    assert len({r['check'] for r in rows})==n
    return f"{sum(r['passed']=='True' for r in rows)}/{n}"
def suite(tag,dev):
    folder='post-'+tag+'/'
    labels=['product','physics']
    if dev=='metal':
        verified={r['group'] for r in table('validation-only.csv')}
        if not all(tag+'-'+k in verified for k in labels):return '缺完整的锁内回执'
    parts=[]
    for k in labels:
        path=folder+dev+'-'+k
        parts.append(('产品' if k=='product' else '物理')+' '+passed(path+'-common.csv',45)+' 和 '+passed(path+'-needle.csv',6))
    return '，'.join(parts)
def amt(t):return f'{int(t)//60} 分 {int(t)%60:02d} 秒'
ts=json.loads(read('tests.json'))
assert ts['workspace']==count_tests('workspace.log')
assert len(table('extra-status.csv'))==ts['workspace']['ignored']
assert sum(ts['ignored'].values())==ts['workspace']['ignored']
assert ts['switch']==[1,1,1]
s=table('summary.csv')
assert len(s)==8 and [r['scene'] for r in s if r['qualified']=='True']==['phone_dark']
assert all(r['speedup']=='' for r in s if r['qualified']!='True')
assert json.loads(read('totals.json'))['full_speedup'] is None
assert len(table('included.csv'))==77 and len(table('conflicts.csv'))==273
assert len(table('port-check.csv'))==31
assert len(table('accepted-logs.csv'))==16
assert len(table('post-r8/mapping.csv'))==2
r8=count_tests('post-r8/workspace.log')
if r8 and r8['passed']+r8['failed']<697:r8=None
if r8 and r8['failed']==0 and not (z/'workspace.ok').exists():r8=None
r8fails=re.findall('^test (\\S+) \\.\\.\\. FAILED',read('post-r8/workspace.log'),re.M)
r8message='、'.join(r8fails)
(z/'tests.json').write_text(json.dumps(dict(head=read('post-r8/revision.txt').strip(),workspace=r8,failures=r8fails,cpu=suite('r8','cpu'),metal=suite('r8','metal')),indent=2)+'\n')
extras=ts['ignored']
summary='，'.join(r['test'] for r in table('extra-status.csv') if r['status']!='PASS')
print('r7',ts,'r8',r8,suite('r8','metal'))
assert len(re.findall('^OK$',read('post-r8/audit-native.log'),re.M))==1
assert count_tests('post-r8/strict.log')['passed']==9
assert count_tests('post-r8/furnace.log')['passed']==2
assert sum(map(int,re.findall(r'^Ran (\d+) tests?',read('post-r8/python-cpu.log'),re.M)))==298
assert 'FAILED (' not in read('post-r8/python-cpu.log')
tests=f"""# 回归、物理和时序验证

## 冻结版 c02cd7cd

| 检查 | 结果 |
|---|---|
| [Rust 工作区全量测试](workspace.log) | {stats(ts['workspace'])}。未做名称过滤，使用 --no-fail-fast |
| [默认跳过项的执行清单](extra-status.csv) | {extras['PASS']} 通过，{extras['FAIL']} 失败，{extras['PENDING']} 未完成。仅统计有结果的名称，复跑不重复加分 |
| [Metal 功能专项](metal-correctness.log) | 27/27，已包含在上行 |
| [独立动画槽位切换](switch-0.log) | 3/3，[第二次](switch-1.log)及[第三次](switch-2.log)均通过，整段动画另计 |
| [Python](python-final.log) | {ts['python']} 项通过。另有[审查脚本](python-audit-native.log) 28 项和[体积附加测试](python-volume9-recheck.log) 5 项 |
| Blender 桥接 | [相机裁切](test_camera_clip.log)和[可编辑布尔](test_editable_booleans.log)通过 |
| 体积 | [冻结的 6397 条与新生成的 5432 条射线](cpu-pre.log)均为有限 RGB。[体积窗口](volume-window.log)与[分支窗口](branch-window.log)通过。雾中故障配置一直禁用 |
| [R1 独立物理复核](physics/metal-reference.csv) | {passed('physics/metal-reference.csv',45)} |
| R7 原生 CPU | {suite('r7','cpu')} |
| R7 原生 Metal | {suite('r7','metal')} |

{('未过或缺失的附加项为 '+summary+'。') if summary else '51 项另外启动的测试均有通过记录。'}附加项使用冻结测试程序。雾与终点光源检查只覆盖可运行的安全档，不代表禁用配置通过。[网络测试](network-test.log)第一次受沙盒限制，随后单独验证通过。

[完整动画审查](core-animation.log)串行与双槽对照。original 和 motion 各两种模式以及 history 普通输出的 12 帧均一致。history 直接输出的第 0 帧只有 **50.638 dB**，低于 55 dB，审查提前终止。glass 和 reuse 的后续用例未执行，不能将它们标为通过。上轮在多种帧和两种模式也出现过间歇偏差。第 0 帧没有前帧可借，优先排查初始缓冲清空、读回与双槽同步。现有证据尚不能锁定其中一处。该测试和 17 帧算法对拍是两项独立失败。

最后两项附加测试在 48402 号锁内独立执行，使用[覆盖前归档的冻结版测试程序](r7-archived.sha256)，[WASM 场景](wasm-timing.log)加载了 4580 个三角形。两项均归冻结版，与同票 R8 的测试计数分开。

[默认原生窗口](workspace.log)的 GPU 与 CPU 对照为 **36.8 dB**，R8 [全量回归](post-r8/workspace.log)仍为 36.8 dB，要求超过 **38 dB**。在[融合内核](window-fusion.log)也失败。[按场景参数](window-scene.log)和[严格档](window-strict.log)通过。上轮接 R7 后也记录了同样的失败，尚不能确定是反弹深度、方向性模型还是其他差异造成。没有改门槛或用另一个配置覆盖结果。

[运动测试](MOTION.md)中视频加速路径未达标。17 帧诊断与六秒手机片的整段验收分开，不替代逐帧时间稳定性和线性复验。

## 追加 R8 后的 85240dbd

| 检查 | 结果 |
|---|---|
| [全目标编译检查](post-r8/check.log)、[完整测试构建](post-r8/no-run.log) | 通过 |
| [白炉](post-r8/furnace.log) | 默认 2/2。另两个默认跳过的白炉测试在下一行单独执行 |
| [严格物理](post-r8/strict.log) | 9/9，含两项白炉 |
| [R7 设置](post-r8/transport.log)、[R8 选灯与布局](post-r8/light-tests.log) | 4/4 和 3/3 |
| [Python CPU](post-r8/python-cpu.log)、[审查脚本](post-r8/audit-native.log) | 298/298 和 28/28 |
| 原生 CPU | {suite('r8','cpu')} |
| 原生 Metal | {suite('r8','metal')} |
| Rust 工作区 | {stats(r8)}{('。失败测试为 '+r8message) if r8message else ''} |

[选灯与射线分组的冲突修正](CONFLICTS.md)后，旧的 Python 布局测试仍把两个标量描述为填充数组，首次[回归失败](post-r8/pre-fix/python-layout.log)。新版逐字核对 12 个字段及引用。独立审查目录起初[缺源码夹具](post-r8/pre-fix/fixture.log)，从同一提交导出渲染器源码后重测。测试修订没有改变被测二进制。

物理测试回执见[锁内核验](validation-only.csv)及[版本映射](post-r8/mapping.csv)。选择接口适配器时的名称 native-r7 表示内置场景传输接口，实际被测版本按 [SHA 和二进制散列](post-r8/receipt.json)核验。审查线另有[空间项 7/9](post-r8/upstream.csv)。d110 的 37% 到约 0.1% 属于审查线记录，本轮没有用该数值计分。物理测试也不替代任何场景的同画质验收。
"""
(p/'TESTS.md').write_text(tests)
q=table('queue.csv')
assert all(r['fifo_verified']=='True' and float(r['held_s'])<570 for r in q)
def total(q,key):return sum(float(r[key]) for r in q)
def label(q):return f"{len(q)} 张票，排队 {amt(total(q,'wait_s'))}，持锁 {amt(total(q,'held_s'))}，单次最长 {amt(max(float(r['held_s']) for r in q))}"
first=[r for r in q if r['label']!='r8']
print(label(q))
(p/'HANDOFF.md').write_text(f"""# 第十二轮交接

计时与复查分别固定在 c02cd7cd 和 85240dbd。报告提交只补充证据和测试，不把 R7 的成绩记在 R8 上。

## 队列

- 七线冻结版与回归共 {label(first)}。
- 包含事后检查在内共 {label(q)}。等待不占锁，单次持锁上限 570 秒。
- [按票明细](queue.csv)和[系统收放记录](leases.txt)已核对。保留[退出原因](INCIDENTS.md)与[CPU 作业核验](monitor/quality-peers.csv)。当前客户端只使用共享 FIFO。下一轮开始前须确认没有尚在运行的同任务。

## 接续顺序

1. 根据[下一轮约定](NEXT.md)验证 R8 基线。上次 [09:40 的更新](pending-refs.txt)在七线有 64 笔，[超大场景](huge-next.txt)再有 83 笔。它们都不在本轮冻结样本内。先 fetch，再按依赖逐笔比较，缺乏全套不退步证据的增量不设为默认。
2. 真实场景先做无计时的可复核场景导出和高样本参考。每个场景单票尽量覆盖同一版本所有计时档。只要外部 Blender 在活动，正式计时仍然放弃。Classroom 避开故障样本数。在 Monster 和 Classroom 对照超大场景线的通用采样分配和实测 Cycles 32 样本，按 audit 检查两端控制项和深度。
3. 速度内核线优先看[逐跳表](HOPS.md)中 Monster 的第 1、2 次间接查询和香水的主射线。R8 的 flat_lights 和 packet_shift 必须独立传递。视频加速线先核对[半径为零仍失败的证据](MOTION.md)。原生窗口 36.8 dB 和 history 首帧的双槽差异都未解决，不能切换到另一档作为默认通过。
4. 音箱重新建完整参考。香水、体积、焦散和手机都要按新冻结版本重测。第十三版手机片用 film36.nb 重新生成共同参考，不能把旧片、短测和正式 181 帧混用。已知导致 Hang 的雾中限幅组合继续禁用。
5. [指定留出与大场景预检](readme-preflight/REPORT.md)只覆盖文件可用性和参考资源。留出不得参与调参和选择版本。定稿时同机同版本交完整真值，慢于 Cycles 的结果原样写入。

原始证据保留在共享报告目录。仓库中为便于审阅的精简文本与[复现说明](replay/README.txt)。没有改动共享队列、其他分支及旧冻结工作树。
""")
