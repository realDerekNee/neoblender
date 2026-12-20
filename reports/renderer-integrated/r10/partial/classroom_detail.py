"""Partition the benchmark high-frequency MSE on a fixed grid, without changing the scoring rule."""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
o=Path(__file__).resolve().parents[1]
q=o/'partial'
b=o/'production/classroom'
def image(name):return np.asarray(Image.open(b/(name+'.png')).convert('RGB'),dtype='float64')/255
full=(o/'reference-pairs/evidence.json').is_file() and (o/'production.csv').is_file()
if full:
    proof=json.loads((o/'reference-pairs/evidence.json').read_text())
    assert proof['head']==(o/'revision.txt').read_text().strip()
    assert hashlib.sha256((b/'cycles_512r.png').read_bytes()).hexdigest()==proof['display']
    ref=image('cycles_512r')
    source=o/'production.csv'
else:
    assert json.loads((q/'classroom384-proof.json').read_text())['source']==(o/'revision.txt').read_text().strip()
    ref=np.load(q/'classroom384-analysis.npy').astype('float64')/255
    source=q/'classroom384.csv'
assert ref.shape==(1080,1920,3)
strength=np.mean((ref-uniform_filter(ref,(7,7,1)))**2,axis=2)
mask=strength>=np.quantile(strength,0.90)
with source.open() as f:
    expect={r['trial']:float(r['detail']) for r in csv.DictReader(f) if r.get('scene','classroom')=='classroom'}
def blocks(z): return z.reshape(6,180,8,240).sum((1,3)).ravel()
pixels=blocks(mask)
assert pixels.sum()==mask.sum() and np.all(pixels>0)
def sums(tag):
    x=image(tag)
    err=np.square((x-ref)).mean(axis=2)*mask
    assert abs(-10*math.log10(float(err.sum()/mask.sum()))-expect[tag])<1.e-8
    return blocks(err)*255**2
cy,base,joint=[sums(x) for x in ('cycles_32','neo_32','neo_32joint')]
inc=joint-base
n=int((inc>0).sum())
top=np.argsort(-inc)[:3]
rows=[]
for i in range(48):
    rows.append(dict(x=(i%8)*240,y=(i//8)*180,detail_pixels=int(pixels[i]),cycles_mse=cy[i]/pixels[i],standard_mse=base[i]/pixels[i],joint_mse=joint[i]/pixels[i],change_sse=inc[i],reference_spp=512 if full else 384,diagnostic=True))
with (q/'classroom-detail.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
s=f"""# Classroom 全幅联合预滤的细节差异

采用{'正式 512 样本共同参考' if full else '仅供诊断的 384 样本参考'}。使用真实场景评分程序对全图定义的同一细节掩码，将 {int(pixels.sum()):,} 个入选像素按固定的 8 列 × 6 行划分。每块 240 × 180 像素，坐标从左上角零起算。各块按实际细节像素数加权后，复算的细节 PSNR 与原评分之差小于 0.00000001 dB。

相对标准档，联合预滤在 48 块中有 {n} 块的细节均方误差增大。全图细节均方误差从 {base.sum()/pixels.sum():.2f} 变到 {joint.sum()/pixels.sum():.2f}，实测 Cycles 档为 {cy.sum()/pixels.sum():.2f}。单位为 8 位显示值的平方。按新增平方误差总量排序，最值得核查的三个区域如下。

| 左上角 x, y | 细节像素 | Cycles | 标准 | 联合预滤 |
|---|---:|---:|---:|---:|
"""
for i in top:
    row=rows[i]
    s+=f"| {row['x']}, {row['y']} | {pixels[i]:,} | {row['cycles_mse']:.2f} | {row['standard_mse']:.2f} | {row['joint_mse']:.2f} |\n"
s+="\n三个区域按额外损失定位，用于复现满幅差异。每块的像素数不同，不能把表格三行直接平均成全图分数。该诊断不改变正式门槛，不用于挑选合格种子。\n\n[完整分区](classroom-detail.csv) · [计算程序](classroom_detail.py)\n"
(q/'CLASSROOM.md').write_text(s)
print('Classroom detail mask and 48 tiles checked',int(pixels.sum()),n,'worse')
