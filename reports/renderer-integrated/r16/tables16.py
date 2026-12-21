"""Offline. Keep the base as the sole baseline and preserve all failures and the four reclassified targets."""
from receipts16 import *
import statistics as st
def data(name):return list(csv.DictReader((r/name).open()))
def fmt(x):return '—' if x is None else f'{x/1000:.4f}'
def number(s):return float(s) if s else None
def textnum(s,dec=1):return '—' if s is None else f'{s:,.{dec}f}'
def output(name,lines):(r/name).write_text('\n'.join(lines)+'\n')
stills={(a['scene'],a['stage']):a for a in data('still-gates.csv')}
seeds=data('still-seeds.csv')
previous={z['scene']:z for z in data('../r15/final/summary.csv')}
labels={'phone':'手机','perfumeRam':'香水','speaker':'音箱','classroom':'Classroom','monsterPanel':'Monster',
        'volumeSeries':'体积','water':'焦散','film':'六秒手机片','springPair':'Spring','junk':'Junk Shop'}
ids={'phone':'phone_dark','perfumeRam':'perfume_glass','speaker':'speaker_light','classroom':'classroom',
     'monsterPanel':'monster','volumeSeries':'volume','water':'water','film':'film','springPair':'spring','junk':'junk'}
def lookup(label,name):
    if label=='volumeSeries' and name not in ('base','transmission','layered-tests','normal','glass-test','textures','bump','direct'):
        return stills.get(('volumeLater',name))
    return stills.get((label,name))
def film():
    for f in ['reel-results.json','reel-progress.json']:
        if (r/f).is_file():return read(r/f)
    return {}
def film_stages():
    vs=r/'reel-variants.csv'
    if vs.exists():return {z['stage']:z for z in data(vs.name)}
    return {'base':film()['movie']} if film().get('movie') else {}
def overview():
    a0=film()
    rows=[]
    certified=[]
    gaps=[]
    reasons={
     'phone':'追踪与标准降噪。平均样本数按实际记录',
     'speaker':'追踪为主，标准降噪也占用两百多毫秒。MacBook 提速线接续',
     'perfumeRam':'两种辅助图调度都挂起。瓶内碎斑减少，暗部与倒影待复核',
     'volumeSeries':'透射版与覆盖率版分别在融合内核挂起，基线单票诊断也未追平噪声',
     'water':'多界面路径噪声超线，未走停用的级联配置',
     'classroom':'首要成本是追踪，标准降噪本身也超过 10× 的整帧预算',
     'monsterPanel':'独占监控缺帧。未计分的输出显示接触光最耗时，法线和纹理使通道偏差增加',
     'junk':'实例追踪和输出交接，按工程特征自动分流',
     'springPair':'WindowServer 两次触发恢复，诊断又触发磁盘保护。上次有效为 R14 F2 的 3.682×',
     'film':'时域 181 帧全为关键帧。候选发生设备恢复，缺整片对照和线性结果'}
    for k,name in labels.items():
        prev=previous[ids[k]]['ratio']
        a=lookup(k,'base')
        neo=cy=None;ok=False
        why=reasons[k]
        if k=='film':
            neo=a0.get('movie',{}).get('ms')
            if a0.get('control_frames')==181:cy=a0['cy_s']*1000
            why+=f"。对照 {a0.get('control_frames',0)}/181，参考 {a0.get('reference_frames',0)}/181"
        elif a:
            neo=number(a['neo_ms']);cy=number(a['cy_ms'])
            ok=bool(neo and cy and a['n']==a['seeds'] and k not in ['springPair','perfumeRam','water','volumeSeries'])
            if k in ['water','volumeSeries','perfumeRam']:
                if a['n']!=a['seeds']:why+=f"。噪声上界 {float(a['noise']):.3f}% 对 {float(a['cy_noise']):.3f}%"
                if k in ['volumeSeries','water'] and a['n']==a['seeds']:why+='。专项仍待核验'
        if cy and neo:
            gap=neo-cy
            delta=('快 ' if gap<0 else '慢 ')+f'{abs(gap)/1000:.4f} 秒'
            if not ok:delta='仅原耗时'+delta
        else:delta='不可比'
        if ok:
            speed=cy/neo
            outcome=f'{speed:.3f}×'
            matching=[z for z in seeds if z['scene']==k and z['stage']=='base']
            def median(key):
                vals=[float(z[key]) for z in matching if z[key]]
                return st.median(vals) if vals else None
            trace,denoise=median('trace'),median('denoise')
            certified.append(dict(scene=k,name=name,cy_ms=cy,neo_ms=neo,ratio=speed,source=trees['base'],
                                owner=matching[0]['owner'],trace_ms=trace,denoise_ms=denoise,
                                noise_max=a['noise'],cycles_noise=a['cy_noise'],bias=a['bias'],channel=a['channel'],
                                admissible_for_review='yes' if speed>=1 else 'no'))
            gaps.append((neo-cy/10,name,trace,denoise,cy/10,max(neo-cy,0)))
        else:outcome='无分'
        rows.append([name,'R16',fmt(cy),fmt(neo),delta,outcome,(f"{float(prev):.3f}×" if prev else '—'),why])
    old=(r.parent/'r14/final2/README-DATA.md').read_text()
    for fields in [
        ['Lone Monk','2.4725','3.4316','原耗时慢约 0.959 秒','暗约 90.29%，Mist 和 Noisy Image 近似错误'],
        ['Barcelona Pavilion','3.0998','2.6086','原耗时快 0.4912 秒','偏暗 11.06%，世界光丢失方向'],
        ['Racing car','10.3850','—','不可比','合成器通道组合 {0,2} 不支持'],
        ['Scanlands','16.5737','—','不可比','实例几何上的 AO 与倒角查询不支持']]:
        name,cy,neo,delta,why=fields
        assert f'| {name} | {cy} | {neo} |' in old
        rows.append([name,'R14 F2',cy,neo,delta,'无分','—',why])
    assert len(rows)==14
    assert len(certified)<10
    table(certified,r/'qualified.csv')
    doc=['# 十四个优化目标','',
         '只有同一场景两端都通过线性门且专项完整的行才给同画质倍数。表中时间单位为秒，差额按一次热帧计算，影片按整片计算。无分行的原耗时只能排查，不能用来宣传快慢。','',
         f"R16 固定基线为 {trees['base'][:12]}。内部十项中 {len(certified)} 项达到当前验收，{sum(a['ratio']>1 for a in certified)} 项快于 Cycles。没有全套几何平均或最差倍数。末四行仅为 [R14 第二次尝试](../r14/final2/README-DATA.md) 的故障记录，已改列优化目标，不参与 R16 统计。",'',
         '|工程|数据来源|Cycles|Neo|相差|同画质|R15 同画质|主要问题或限制|','|---|---|---:|---:|---|---:|---:|---|']
    doc+=['|'+'|'.join(z)+'|' for z in rows]
    doc+=['','## 达标项距离目标还有多远','',
          '下表按整帧距离 10× 的绝对耗时差降序排列。实例的追踪列是实例后端计时，不含交接和后处理。各分项分别取中位数，未测分项留空。','',
          '|项目|追踪 ms|降噪 ms|追平还需省 ms|10× 预算 ms|达到 10× 还需省 ms|','|---|---:|---:|---:|---:|---:|']
    doc+=[f'|{n}|{textnum(t)}|{textnum(d)}|{textnum(s)}|{textnum(b)}|{textnum(g)}|' for g,n,t,d,b,s in sorted(gaps,reverse=True)]
    output('OVERVIEW.md',doc)
    short=[a for a in certified if a['ratio']>=1]
    output('SHOWCASE.md',['# 对外展示初筛','',
      '仅列同机同版通过画质门且不慢于 Cycles 的项目，渲染图仍须人工复看后才能选入。此页不代表全套胜率。内部审计见 [十四景总表](OVERVIEW.md)。','',
      '|项目|Cycles 秒|Neo 秒|同画质|','|---|---:|---:|---:|']+[f"|{x['name']}|{fmt(x['cy_ms'])}|{fmt(x['neo_ms'])}|{x['ratio']:.3f}×|" for x in short])
    print(len(certified),'qualified',len(short),'not slower')
def matrix():
    shots=film_stages()
    cells=[]
    for n in trees:
        for scene,label in labels.items():
            a=lookup(scene,n)
            status='缺测';ms=delta=slow=worse=None
            if scene=='film':
                if n in shots:status='影片单端或缺线性';ms=shots[n]['ms']
                elif n=='direct' and q.get('stage-direct',{}).get('rc'):status='设备恢复'
            elif a:
                ms=a['neo_ms'];delta=a['delta_ms'];slow=a['slow'];worse=a['degraded']
                if not a['cy_ms']:status='单端'
                elif a['n']!=a['seeds']:status='未过线性门'
                elif scene=='perfumeRam':status='仅辅助图诊断'
                elif n!='base' and (delta in [None,'']):status='缺父版'
                elif worse=='1':status='质量变化待核'
                elif slow=='1':status='纠偏有耗时成本'
                else:status='本档通过'
            elif scene=='volumeSeries' and n in ('coverage','transmission'):status='设备恢复'
            elif scene=='monsterPanel' and (r/'monsterPanel'/n/'quality.json').is_file():status='整票弃用'
            elif scene=='springPair' and (r/'springBuffer'/n/'quality.json').is_file():status='单端弃票'
            elif scene=='perfumeRam' and n in ('base','transmission'):status='设备恢复'
            cells.append(dict(stage=n,parent=parents.get(n),item=label,scope=scene,result=status,ms=ms,
                        delta_ms=delta,slow=slow,failed_or_worse=worse,default='baseline' if n=='base' else 'pending'))
    assert len(cells)==160
    table(cells,r/'matrix.csv')
    print('measured',sum(bool(a['ms']) for a in cells),'of 160')
if __name__=='__main__':
    overview();matrix()
