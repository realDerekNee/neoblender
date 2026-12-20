from pathlib import Path
import subprocess as sp,sys,re,json,hashlib
i=int(sys.argv[1])
o=Path('../../neoblender-renderer/integrated/r12')
ts=Path('.integrate')/f'resolve12-{i}'
def apply(j,f,n,a,b):
    if i==1 and j==0:
        reason=['保留玻璃折射率为 1 时的单位能量。','严格档省略方向和焦散字段。','集成闭包需要双层材质、粗糙度、透明和参考法线参数。','严格档使用固定互易模型，产品档按场景赋值。','保留生产布艺、背光、清漆法线和双层材质。','保留凹凸可见性与额外波瓣。','普通波瓣用严格档访问器，保留额外波瓣提前返回。','折射检查经严格档访问器。','同时核验几何法线方向、概率和焦散，出射补偿改用严格档访问器。','残留能量用严格档分支。','保留透明深度计数及场景的焦散限幅判据。','保留分组光和体积的累加接口。','保留光泽可见性、辅助图状态。','沿用全量状态初始化及曲线、体积和反射辅助函数。','保留有界介质、密度网格和次表面采样。','保留透明穿过、介质和提前轮盘终止顺序。','用场景与生产路径的实际光泽过滤值。','保留双材质、辅助图、可见性、终止优化和发光贡献。','保留体积、选灯、阴影及反向抽样。','逐类深度按集成路径处理，保留射线可见性。','保留锐利焦散与逐场景限幅的优先级。','保留原位累加，不重复加光。','保留波前的飞行记录、网格介质及附加阴影。','波前与融合共用场景光泽过滤条件。','保留多材质发光 MIS 与辅助图，沿用集成玻璃采样。','保留单波瓣、离散透射时的 MIS 与光泽状态。','先给阴影乘路径权重，玻璃局部循环再追踪内联阴影。','可见性掩码保留 27–30 位，漫反射标志独占第 31 位。','同时保留焦散停采规则和窄缝标签 3。'][n]
        t=a
        if n in (1,3,7,9): t=b
        if n in (6,8):t=a.replace('c.directional','use_directional(c)').replace('c.caustics','allowed_caustics(c)')
        if n==26:t=a+b
        if n==27:t=a.replace('diffuse_ray ? (1u << 27)','diffuse_ray ? (1u << 31)')
        if n==28:t=a.splitlines(True)[0]+b[b.index('        uint tag='):]+'        }\n'
        return t,reason
    if i==1 and j==1:
        reason=['保留动画灯组的默认初值。','沿用集成版宿主与着色器参数大小。','保留特性、快门及灯组槽位，统一使用 inline_mode。','存在场景设置或特化时不复用静态库。','保留实际钳制、过滤及体积宏，增加玻璃局部循环宏。','加入玻璃步数，保留光泽上限与体积试采。','保留集成的雾特化缓存容量，按内联模式扩容。','保留场景的焦散和玻璃引导位。','继续用有效光源数。','纹理条带可压实，同时保留准备场景与有限雾的稀疏掩模。','保留体积批次上限，独立限制单样本玻璃批次。','Studio 单独生成相机射线，普通路径恢复紧凑条带分发。','初始化仍只调度一个线程，条带仅用于生成射线和归并。','焦散 eye 仍单独调度，玻璃轮数按步数向上取整。','散射保持每批一个样本，纹理条带按安全预算分批。'][n]
        t=a.replace('inline_opaque()', 'inline_mode()')
        if n==4:t=t.replace(r'#define NB_GLOSSY_LIMIT',r'#define NB_GLASS_WALK {}\n#define NB_GLOSSY_LIMIT')
        if n==5:t=b+''.join(a.splitlines(True)[1:])
        if n==9:t=t.replace('    let compact = core',b[b.index('    let texture_bands'):b.index('    let compact')]+'    let compact = core').replace('|| pack_prepared)','|| pack_prepared || texture_bands)')
        if n==10:t=t.replace('} else if opaque_batch {','} else if walk && film_batch == 1 {\n                    crate::metal_still::walk_batch(packed_samples, w as usize, pass_cap)\n                } else if opaque_batch {')
        if n==11:t='            let strip = MTLSize { width: 64, height: 1, depth: 1 };\n            let tg8 = MTLSize { width: 8, height: 8, depth: 1 };\n'+t
        if n==13:t=t.replace('            for step in 0..if eye.is_some() { 0 } else { max_steps } {',b[:b.index('            for step')]+'            for step in 0..if eye.is_some() { 0 } else { rounds } {')
        if n==14:t=t[:t.index('        batch =')]+b[b.index('        batch ='):]
        return t,reason
    if i==1 and j==2:return a,['保留场景兼容接口。','保留受开关保护的旧玻璃对拍。','保留锐利焦散的直接光深度判定。','已具备体积计数，避免重复。','保留射线回放、锐利焦散与终止判定。','保留本地介质相函数及各向异性。','保留场景过滤与锐利焦散协调。','保留 CPU 玻璃采样开关。','保留测试环境中关闭实验玻璃的默认值。'][n]
    if i==1 and j==3:return (b if n==2 else a),['先用场景值，再兼容渲染设置。','保留捕获场景反弹深度。','加入严格档不影响产品逐场景设置的回归。'][n]
    if i==1 and j==4:return a,'保留 Studio 环境与摄影设置，继续导出 Cycles 配置。'
    raise ValueError((i,j,n))
def finish(j,f,s):
    if i==1 and j==0:
        s=s.replace('bool diffuse_ray = (wbits & (1u << 27))','// Bits 27..30 hold visibility, including the camera bit.\n        bool diffuse_ray = (wbits & (1u << 31))')
    if i==1 and j==1:
        s=s.replace('inline_opaque()', 'inline_mode()')
        a=s.index('                let tg8 = MTLSize {',s.index('let strip = MTLSize'))
        b=s.index('                if rows % 8 != 0 && next_row < total_rows {',a)
        c=s.index('                } else {',b)
        s=s[:a]+s[b:c].replace('if rows %','if coherent || (rows %').replace('next_row < total_rows {','next_row < total_rows) {').replace('                        tg8,','                        if coherent { strip } else { tg8 },')+s[c:]
    if i==1 and j>=2:
        check=(ts/f'{j}.res').read_text()
        if check!=s:print('using R7 equivalence for',f)
        return check
    return s
def g(*args):return sp.check_output(['git',*args],text=True).strip()
assert g('branch','--show-current')=='explore/renderer-integrated'
p=o/f'conflicts-{i}'
assert g('rev-parse','MERGE_HEAD')==(o/'refs.txt').read_text().splitlines()[i-1].split()[1]
details=json.loads((p/'blocks.json').read_text())
out={}
for j,(f,data) in enumerate(details.items()):
    path=Path(f)
    cursor=iter(enumerate(data))
    def fix(m):
        k,row=next(cursor)
        code,reason=apply(j,path,k,*m.groups())
        row['resolution']=reason
        row['resolved_id']=hashlib.sha256(code.encode()).hexdigest()[:10]
        return code
    s=re.sub(r'^<<<<<<< .*?\n(.*?)^=======\n(.*?)^>>>>>>> .*?\n',fix,(p/f'{j}.orig').read_text(),flags=re.S|re.M)
    assert next(cursor,None) is None and '<<<<<<<' not in s
    out[path]=finish(j,path,s)
for path,s in out.items():path.write_text(s)
(p/'resolution.json').write_text(json.dumps(details,ensure_ascii=False,indent=2)+'\n')
if details:sp.run(['git','add','--sparse','--',*details],check=True)
