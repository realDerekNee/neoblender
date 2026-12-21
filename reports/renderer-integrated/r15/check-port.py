"""Inspect, then unit-test the upstream clamp/coverage primitive in isolation. Does not install a port."""
from pathlib import Path
import csv, re, subprocess, tempfile, hashlib
r=Path(__file__).resolve().parent
work=Path('.integrate/rr15/volume-port')
base=(r/'base.txt').read_text().strip()
up='1bd12c00365e1176254249d6d64fb6f25cfd4644'
def source(ref,p):
    return subprocess.check_output(['git','show',ref+':crates/neoblender-render/src/'+p]).decode()
comments={
'metal_pt.metal':[
'集成版 bit 9 决定投影着色。覆盖率助手应放在标志解码后，不能覆盖解码。',
'保留切线、毛发和前置轮盘，另存透明深度与影子状态。',
'先判隐藏面及薄片，覆盖率必须取有效纹理透明度。',
'保留有介质和 limits.w 的终止顺序，影子路径不能重复消耗轮盘。',
'跳过空交点后再判定表面。影子评估不能改动相机深度和雾。',
'保留 PATH_ROW 诊断，跳过影子状态的辅助图与自发光写入。',
'影子评估应复用或复制抽样状态，不能让已判过的普通路径再次判轮盘。',
'无闭包时要分别处理透明延续与普通终止，保留步数限制。',
'保留 delta 玻璃分流，复制抽样器求直接光，不能改变后续 BSDF 维度。',
'现有成对反向采样须保留，只有无 MIS 的直接光能在钳制前乘覆盖率。',
'波前入口须按隐藏标志与贴图计算透明度，不能退回材质常数。',
'波前入口保留 delta 分流与光源选择概率。透明支路不推进主路径抽样器。',
'保留 single 与 delta 两个短路条件，避免重复光源估计。'],
'pathtracer.rs':[
'保留 CPU 的隐藏面、穿透和空交点处理。覆盖率需要使用同一个透明度，且先保存透明深度。',
'影子评估不能写相机环境光、发光、自身辅助图，也不能破坏已终止的状态。',
'保留 delta、MIS、玻璃与实例光源选择，分离影子抽样器及透射深度，保持 CPU 与 Metal 一致。']}
rows=[]
for file in [*comments,'transport.rs']:
    path='pathtracer/transport.rs' if file=='transport.rs' else file
    versions=[source(rev,path) for rev in [base,up+'^',up]]
    with tempfile.TemporaryDirectory(dir=work) as temp:
        names=['baseline','before','patch']
        for name,content in zip(names,versions):(Path(temp)/name).write_text(content)
        p=subprocess.run(['git','merge-file','--diff3','-p',*names],cwd=temp,stdout=subprocess.PIPE)
        paper=p.stdout.decode()
    matches=list(re.finditer(r'(?ms)^<<<<<<< baseline\n(.*?)^\|{7} before\n(.*?)^=======\n(.*?)^>>>>>>> patch',paper))
    assert len(matches)==len(comments.get(file,[]))==p.returncode
    for j,m in enumerate(matches,1):
        snippets=[v.strip().splitlines()[0][:95] if v.strip() else '(insert)' for v in m.groups()]
        rows.append([file,j,1+paper.count('\n',0,m.start()),*snippets,'deferred',comments[file][j-1]])
    if file=='transport.rs':
        helper=paper
        assert 'fn nee_coverage(' in helper
with (r/'port-hunks.csv').open('w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['path','hunk','diff3_line','integration','old','new','decision','integration_notes'])
    writer.writerows(rows)
print(len(rows),'conflicts. Unit test only. No renderer path enabled.',flush=True)
def cut(text,left,right):
    i=text.index(left)
    return text[i:text.index(right,i)]
scale=cut(source(base,'pathtracer.rs'),'fn scale(', '\n}')+'\n}'
layout=cut(helper,'#[repr(C)]','impl Transport')
functions=cut(helper,'    // A partial coverage draw','    #[cfg(target_os')
test=cut(helper,'    #[test]\n    fn direct_light_coverage_precedes_the_sample_clamp','\n    }')+'\n    }'
case=scale+'\nmod transport {\n'+layout+'impl Transport {\n'+functions+'}\n'+test+'\n}\n'
print('Isolated transport source SHA256',hashlib.sha256(case.encode()).hexdigest(),flush=True)
with tempfile.TemporaryDirectory(dir=work) as tmp:
    subprocess.run(['rustc','--edition=2021','--test','-o',tmp+'/test','-'],input=case.encode(),check=True)
    subprocess.run([tmp+'/test'],check=True)
