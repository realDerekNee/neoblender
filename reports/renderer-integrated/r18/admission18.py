"""Document where each incoming change was exercised, without inheriting a group score."""
import csv,shutil
from pathlib import Path
r=Path(__file__).resolve().parent
assert shutil.disk_usage(r).free>4*2**30
terms={
 'r1emitter':'tinyC × 8、drainC、waterNew 已跑，perfumeC 第31块 mark 挂起，有界与无界故障配置均停用',
 'r1check':'tinyC 的 API 与 shader 校验，无独立十场证据',
 'coverage':'音箱未重放 R1 挂起配置，不以普通票替代',
 'library':'仅在候选测试通用库，不重放特化手机 2027',
 'variance':'独立 720p 票挂起。1080p 两颗种子另看，未通过',
 'blocker':'与 Studio 线 AO 合并后只比较整组',
 'pair':'计时、种子、层和辅助图收据检查，非渲染提速',
 'world':'环境采样与重建同测，不能拆成单笔提升',
 'isolation':'保留独占检查。实验中干扰或挂起即弃票',
 'uniform':'统一 12 样本相机预算和源工程覆盖',
 'bump':'Classroom 已能导出，仍超噪声门',
 'camera':'强制场景设置和相机一致，缺证据不计分',
 'guide':'按后续 noisy 与 cameraNew 的接口统一',
 'budget':'check_pair 校验预算',
 'seeds':'逐层核验种子，缺一颗不计分',
 'generic':'手机音箱同票新旧树，无法单独归因',
 'emitter':'小图 gridC 8 组通过，不重放音箱危险配置',
 'speedReport':'报告，不改变渲染路径',
 'cameraNew':'随统一相机和灯光路径测量',
 'texGuard':'贴图诊断与导出检查',
 'mixedAO':'受层与导出检查约束，未完成逐笔十场',
 'bands':'合成同图通过，Scanlands 在第二帧中断',
 'noisy':'随统一 OIDN 测量，不能推定各景无退步',
 'width':'Bump 主入口恢复，仍需降噪',
 'depth':'透明深度随统一构建测量'
}
rows=[]
for name in ('changes.csv','late.csv'):
    for a in csv.DictReader((r/name).open()):
        k=a['name']
        line=a.get('branch') or 'explore/'+('lagging-speed' if k in ('generic','emitter','speedReport') else 'lagging-scenes' if k in ('cameraNew','texGuard') else 'lagging-scenes-hard')
        rows.append([line,a.get('source') or a['sha'],k,a['subject'],a['patch_id'],'unproven','off',terms[k]])
assert len(rows)==len(terms) and set(z[2] for z in rows)==terms.keys()
import subprocess as sp
commit=sp.check_output(['git','rev-parse','362d9d26']).decode().strip()
patch=sp.check_output(['git','show','--format=',commit])
pid=sp.check_output(['git','patch-id','--stable'],input=patch).decode().split()[0]
rows.append(['explore/lagging-scenes',commit,'up362',sp.check_output(['git','show','-s','--format=%s',commit]).decode().strip(),pid,'unproven','off','上游对照见 uniform.csv。两颗种子均偏亮，灯型特化未获完整十场对照'])
with (r/'admission.csv').open('w') as f:
    c=csv.writer(f,lineterminator='\n')
    c.writerow(('line','commit','name','subject','patch_id','individual_10_scene_ab','default','evidence_or_limit'))
    c.writerows(rows)
