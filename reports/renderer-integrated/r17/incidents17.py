"""Export all lease dispositions. Keep system cause separate from an interrupted observation."""
from receipts17 import *
from datetime import datetime,timezone,timedelta
import collections
tz=timezone(timedelta(hours=8))
reasons={
 'lazyPhone':'手机分库特化开，2027 号种子 trace 43、44 作废。系统只标记 gpu_bench 90469 和 WindowServer 671 同为恢复受影响方，触发进程未知。整票撤销，不重试。',
 'lazyChecks':'分库缓存专项通过，常规工作区 743 通过、1 失败。CPU 窗口 36.8 dB 低于 38 dB，另加 CPU 修正后全量通过。',
 'splitChecks':'管线缓存切换专项通过。提速分支整工作区 743 通过，CPU 窗口差异 36.8 dB，原门槛 38 dB。未进入默认。',
 'splitMonster':'回到 R1 关档时 production 73664 第 10 条追踪被系统以影响交互为由终止，整票无效，未重排，未启动同组 Classroom。',
 'abSpring':'R1 叠加版实例引擎 62725 在第二帧触发 GPU Hang，WindowServer 受影响。该补充票不入主表，后续实例对照停止。',
 'guideCpu':'CPU 补丁已使窗口对照通过。测试副本漏带 llms.txt 及中文说明，四项文档测试找不到文件。补同树原文后另跑全量。',
 'movie1':'开始 Cycles 帧 13 时 WindowServer 671 触发 GPU Hang，Blender 56722 为恢复受影响方。未重排，记录首段 13 帧，不作比例。',
 'water':'第三个 2048 样本参考块均值偏离，合并器按原阈值拒绝。整票废弃。',
 'waterPair':'从完整历史原始块重建未计时参考成功。透射候选 7919 号种子的 ideal guide 0+255 640x51 触发 GPU 恢复，此票全部无效。',
 'volume':'未启用路径日志，无法从标准错误确认波前及体积标识，未采信。',
 'tests':'缓存布局断言输出着色器源，命中停止规则，未查到同时段的 Metal 恢复。修正测试校验布局。',
 'speaker':'无法核实 Studio 72020 瞬时状态，未计已有帧。另测未完成的尾段。',
 'fullMirror':'独立双槽动画专项触发 GPU Hang，停用该路径。常规测试的通过不能覆盖故障。',
 'racing':'双层临时文件写盘失败。保留失败，另用经校验的无损几何打包。',
 'scan':'实例首个 film 命令触发 Metal ImpactingInteractivity，停止，不重放。',
 'classroom':'实例导出拒绝嵌套 bump，另测通用 production 入口。',
 'monster':'实例导出拒绝联动灯光 Light controlled falloff，另测通用 production 入口。',
 'racingPacked':'原监控只能证明一个活跃实例进程的归属。换独立逐层检查后完整重测。',
 'monsterFallback':'无法核实 Studio 72020 瞬时状态，已弃票。仅对后续版本另测。',
 'r1speaker':'原树 32 档 2027 号种子 GPU Hang，整票无分。见 r1-faults.json。',
 'r1class':'Cycles 控制图本已超偏差门，后触发可用磁盘警戒。仅对未完成的两个新版本另开票。',
 'speakerSerial':'另测单条在途的限长提交，48 档 365 号种子 GPU Hang，停用。',
 'guideQA':'临时目录过长导致套接字路径超过 SUN_LEN，工作区测试后未能确认 Studio 长间隔状态，未继续。',
 'guideCanary':'启动前套接字长度自检未通过，未派发。缩短到 99 字节。',
 'guideShort':'未计时测试中的 Blender 不属于 cargo 进程组。保守停止，另以测试套接字及两级父进程证明归属。',
 'guideOwned':'测试监控无法证明 Blender 53628 的归属，终止。后续补验会话、父进程与测试套接字。',
 'guideSession':'CLI 的独立构建隔离测试启动 neoblender-copy，监控无法证明归属，停止。后续加验私有目录、所属测试进程和二进制哈希。',
 'guideClean':'完整工作区回归，原 CPU 与 Metal 窗口差异未过 38 dB。详见 qa-checks.csv。',
}
rows=[]
for label,z in q.items():
    if 'RETURN' not in z:continue
    path=r/f'job-{label}.log'
    log=path.read_text(errors='replace')
    marks=[x.strip()[:186] for x in log.splitlines() if any(t in x for t in ('DISCARD','EXCLUDED','Error:','kIOGPU','unverified Blender','competing [','RuntimeError','CPU fallback','verified bridge test child','no space left'))]
    rec=dict(label=label,owner=z.get('owner',''),taipei=datetime.fromtimestamp(z['REQUEST'],tz).isoformat(),seconds=z.get('END',0)-z.get('TAKE',0),
             wait=z.get('TAKE',z['RETURN'])-z['REQUEST'],status=z['rc'],log_sha=sha(path),disposition='完成，另判画质和证据' if not z['rc'] else reasons.get(label,'不计分，见逐票证据及报告'),markers=' | '.join(marks[-3:]))
    rows.append(rec)
table(rows,r/'incidents.csv')
for row in rows:
    if row['status'] and row['label'] not in reasons:print('review',row['label'],row['markers'][:84])
print(len(rows),'returned',sum(bool(z['status']) for z in rows),'invalid','wait',sum(z['wait'] for z in rows),'held',sum(z['seconds'] for z in rows),'maximum',max(z['seconds'] for z in rows))
