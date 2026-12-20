from pathlib import Path
import json,subprocess as sp
o=Path(__file__).resolve().parent
rev=(o/'revision.txt').read_text().strip()
def git(*a):return sp.check_output(['git',*a],text=True).strip()
pending=[r.split() for r in (o/'initial-pending.txt').read_text().splitlines()[1:]]
refs=[r.split() for r in (o/'refs.txt').read_text().splitlines()]
assert sum(int(x[-1]) for x in pending)==33
t=['# 第十一轮冲突与修法','',
   '本轮按原定顺序取七条线的远端头。上轮待合的 33 个提交全部在内，抓取时另有 24 个。合并父节点和待合快照都逐个检查过祖先关系。只在集成分支解冲突。','',
   '| 顺序 | 原分支 | 上轮待合 | 此次增量 | 取用版本 | 合并提交 | 冲突块 |','|---:|---|---:|---:|---|---|---:|']
bodies=[]
total=0
for i,((line,sha,count),(prev,old,announced,n)) in enumerate(zip(refs,pending),1):
    assert prev==line
    git('merge-base','--is-ancestor',announced,sha)
    git('merge-base','--is-ancestor',sha,rev)
    row,=[f for f in git('log','--first-parent','--merges','--format=%H %P','dd51d3cd..'+rev).splitlines() if f.endswith(sha)]
    key=row.split()[0][:8]
    c=o/f'conflicts-{i}'
    decisions=json.loads((c/'resolution.json').read_text())
    raw=json.loads((c/'blocks.json').read_text())
    assert {p:len(v) for p,v in decisions.items()}=={p:len(v) for p,v in raw.items()}
    m=sum(len(v) for v in decisions.values());total+=m
    t.append(f'| {i} | `{line}` | {n} | {count} | `{sha[:8]}` | `{key}` | {m} |')
    if not m:continue
    bodies.extend(['',f'## {i}. {line}','','行号取三方合并现场。[冲突块](conflicts-%d/blocks.json)和[逐项决定](conflicts-%d/resolution.json)保留原文及指纹。'%(i,i)])
    for file,items in decisions.items():
        bodies.extend(['',f'### `{file}`',''])
        for r in items:
            bodies.append(f"- 第 {r['line']} 行，结果 `{r['resolved_id']}`。{r['resolution']}")
assert total==38
t+=['',f'共 {total} 个冲突块。另有三类可自动合并但会影响行为或编译的改动。','',
    '- 体积与快门。体积模式的函数常量改为独立的 18 号槽，保留快门掩码和体积专用化。补齐合并后缺少的管线参数。对应提交 `9e19f56d` 和 `170b2ebe`。',
    '- 真实场景毛发与 Studio 的射线可见性。毛发颜色表和透射可见性原来复用了材质标志第 27 位。索引移到 Rust 和 Metal 一致的独立字段，用一基偏移保留零值语义，材质标志和原材质参数保持独立。',
    '- 真实场景与产品档。按 .blend 实际钳制和过滤选择开关，保留总、光泽、漫反射、透射、体积、透明六项深度。诊断性联合预滤仍需显式请求。本轮正式计时只收标准质量回执。','',
    '布艺修复 `6e36967a` 已在起点的祖先中，合并新快照后再次核对，未重复摘取。见[版本核验](port-check.csv)和[R6 补丁对应关系](r6-patch-ids.txt)。']
(o/'CONFLICTS.md').write_text('\n'.join(t+bodies)+'\n')
print('verified',total,'decisions and',len(refs),'integrated snapshots')
