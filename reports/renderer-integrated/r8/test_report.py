"""Read unfiltered output and verify every separately exercised ignored test by full name."""
import json,re
from pathlib import Path
o=Path(__file__).resolve().parent
def read(path):
    p=o/path
    return p.read_text(errors='replace') if p.is_file() else ''
def rust(buf):
    counts=[list(map(int,m)) for m in re.findall(r'test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out;',buf)]
    return [sum(v[i] for v in counts) for i in range(5)]
w=read('workspace.log')
rw=rust(w)
ro=rust(read('post-r6/initial/workspace.log'))
ignore=set(re.findall(r'^test (\S+) \.\.\. ignored',w or read('post-r6/initial/workspace.log'),re.M))
passed=set()
checks=[f'{k}.log' for k in ['directional','wasm-timing','bvh-timing','network-test','color','dump','cpu-extra','metal-correctness']]
checks += [f'{kind}-{label}{suffix}.log' for label in ('physics','control','product','capped','fused') for kind,suffix in [('fog',''),('terminal','-0'),('terminal','-1')]]
problems=[]
for n in checks:
    b=read(n)
    if (not b or 'test result: ok.' not in b or re.search(r'FAILED|failed assertion|panicked at|^error:',b,re.M)):
        problems.append(n)
    names=set(re.findall(r'^test (\S+) \.\.\. ok',b,re.M))
    if n.startswith(('fog-','terminal-')) and 'test result: ok. 1 passed; 0 failed;' in b and '\nok\n' in b:
        names.add(re.search(r"^test (\S+) \.\.\. EMITTER ", b, re.M)[1])
    passed |= names
(o/'extra-status.txt').write_text(''.join(('PASS ' if name in passed else 'PENDING ')+name+'\n' for name in sorted(ignore)))
python=read('python-final.log')
np=sum(int(x) for x in re.findall(r'^Ran (\d+) test',python,re.M))
nok=len(re.findall(r'^OK$',python,re.M))
br=read('bridge.log')
bridge='explicit planes OK' in br and 'Editable Boolean regression passed' in br
switch=sum(rust(read(f'switch-{k}.log'))[0]==1 for k in range(3))
gs='test tests::gpu_matches_cpu_switching_slots_preserves_history ... ok' in w
ok=bool(w and rw[0]==sum(ro[:2]) and not rw[1] and not rw[4] and rw[2]==len(ignore)>0 and not (ignore-passed) and not problems and switch==3 and np==219 and nok==12 and bridge and gs)
result=dict(workspace=rw[0],failed=rw[1],ignored=rw[2],filtered=rw[4],extra_ok=len(ignore&passed),extra_total=len(ignore),logs_to_review=problems,python=np,python_ok_suites=nok,blender=bridge,isolated_slot_checks=switch,slot_workspace=gs,successful=ok)
(o/'tests.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
lines=['# R8 回归与专项','',
'**'+('修后全回归与专项通过。' if ok else '尚不能宣称全部通过，见待处理项。')+'** 本表针对 R6 落点 e6377f99 及其测试补丁。实际产品代码相同。计时候选 6ae2578f 与 R6 版本分别留存。','',
'| 测试 | 修后结果 | 证据 |','|---|---|---|',
f'| Rust 工作区 Release，无过滤，单线程 | 通过 {rw[0]}，失败 {rw[1]}，默认忽略 {rw[2]}，过滤 {rw[4]} | [完整日志](workspace.log) |',
f'| 逐个核销默认忽略的用例 | {len(ignore & passed)}/{len(ignore)} | [按测试全名](extra-status.txt) |',
f'| Python 发现测试与独立采样 | {nok}/12 组通过，共执行 {np} 项 | [日志](python-final.log) |',
f'| Blender 5.3 相机裁剪和可编辑布尔 | {"2/2" if bridge else "待验"} | [日志](bridge.log) |',
'| 原生 bpy、四个示例检查、Three.js 与 GLB 往返 | 通过 | [CLI](post-r6/ci.log) |',
'| 四项体积解析测试，两档独立进程 | 4/4、4/4 | [开放](post-r6/volume-clamp-0.log) · [限幅](post-r6/volume-clamp-1.log) |',
f'| 单双缓冲切换，原 55 dB 下限 | 工作区{"通过" if gs else "未确认"}，独立复核 {switch}/3 | [1](switch-0.log) · [2](switch-1.log) · [3](switch-2.log) |',
'| 审查线通用项与小灯 | CPU、Metal 两档均 45/45 和 6/6 | [物理复核](post-r6/REPORT.md) |','',
'## 复核前发生的失败','',
'冻结后首次回归发现第七个求交循环缺少预算保护，以及一个 FIFO 单测受本轮客户端截止时间影响。5110db91 补齐求交保护，单测隔离真实时钟。停止重试标志由 0db25322 修复。见[处置记录](CONFLICTS.md)。','',
f'R6 第一遍无过滤工作区在三个测试线程下通过 {ro[0]}、失败 {ro[1]}。四个体积用例沿用旧限幅，第五个是交替使用渲染缓冲区的第 9 帧，非玻璃场景只有 11.610 dB。另有独立体积探针未传入 Metal 全局函数常量。[首次日志](post-r6/initial/workspace.log) · [探针](post-r6/initial/metal-correctness.log) · [测试补丁](post-r6/test-fix.patch)。','']
if gs and switch==3:
    lines+=['动画切换在修后单线程全回归与三个独立进程中未再出现，未更改动画实现或 55 dB 门。第一次并行运行仍是待追踪的风险，不能仅凭串行通过断言并发问题已经消失。','']
else:
    lines+=['动画切换首次异常尚未排除，保持原 55 dB 门。','']
if problems or ignore-passed:
    lines+=['待复核日志包括 '+ '、'.join(problems or ['见按测试全名的未完成项'])+'。','']
lines+=['[复核统计](tests.json) · [执行脚本](replay/verify8.py) · [测试二进制](post-r6/final-test-bins.sha256) · [修后编译](post-r6/test-rebuild.log) · [CPU 专项](cpu-extra.log) · [Metal 专项](metal-correctness.log) · [BVH](bvh-timing.log) · [WASM](wasm-timing.log) · [网络](network-test.log)']
(o/'TESTS.md').write_text('\n'.join(lines)+'\n')
