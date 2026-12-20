"""Render only scheduling information from the unscored Cycles smoke tests."""
import csv,json,hashlib,subprocess,sys,re
from pathlib import Path
p=Path(__file__).resolve().parent
def get(f):return json.loads(f.read_text())
subprocess.run([sys.executable,p/'source.py'],check=True)
subprocess.run([sys.executable,p/'costs.py'],check=True)
leases={x['pid']:x for x in csv.DictReader((p.parent/'queue.csv').open()) if x['fifo_verified']=='True'}
data=list(csv.DictReader((p/'cost.csv').open()))
names={'barcelona-pavilion':'Barcelona Pavilion','lone-monk':'Lone Monk','racing-car':'Racing car','scanlands':'Scanlands','spring':'Spring','junk-shop':'Junk Shop'}
assert list(names)==[x['scene'] for x in data]
opened=0; costs=0; pilots=0; missing=[]; verified=[]
def f(s,n=2):return f'{float(s):.{n}f}' if s else '—'
for r in data:
    k=r['scene']
    assert r['certification']=='False'
    for mode in ('open','cost'):
        path=p/(k+'-'+mode+'.json')
        if not path.is_file():continue
        j=get(path)
        assert j['owner'] in leases and j['version']=='02f0899d78e3' and j['blender']=='5.3.0'
        assert j['cam'] and j['action']==mode and not j['eligible']
        if mode=='open':opened+=1
        elif k in ('spring','junk-shop'):pilots+=1
        else:
            costs+=1
            assert [z['seed'] for z in j['times']]==[65027,66736]
            assert float(r['first_s'])>0 and float(r['warm_s'])>0
        verified.append([k,mode,j['owner'],hashlib.sha256(path.with_suffix('.log').read_bytes()).hexdigest()])
    if r['missing_images'] and int(r['missing_images']):
        raw=(p/(k+'-cost.log'))
        if raw.exists():
            rec=[json.loads(t.split(' ',1)[1]) for t in raw.read_text().splitlines() if t.startswith('ASSET_OPEN ')]
            if rec:
                for x in rec[-1].get('unresolved',[]):missing.append(f"{names[k]} 中 {x['name']} 对应的外部文件 {x['basename']} 未找到，Blender 报告的引用数为 {x['users']}。")
with (p/'checksums.csv').open('w') as fid:
    w=csv.writer(fid,lineterminator='\n')
    w.writerow(['scene','test','owner','log_sha256']);w.writerows(verified)
# A discarded run cannot supply any time, image, or score. Keep only
# file compatibility, peak process memory and its reason for exclusion.
resource_only=[]
for key in ('spring','junk-shop'):
    log=p/(key+'-cost.log')
    text=log.read_text()
    assert 'DISCARD ' in text and 'Studio worker changed' in text
    assert not re.search('IOGPU|GPU Hang|fallback|Metal retry|MTLCommandBufferError',text,re.I)
    result,=[json.loads(x.split(' ',1)[1]) for x in text.splitlines() if x.startswith('ASSET_METAL ')]
    assert result['source']==get(p/'sources.json')[key] and result['owner'] in leases
    assert ' end '+result['owner']+' 0' in text and not result['eligible']
    draw,=result['times']
    assert draw['n']==1
    resource_only.append(dict(scene=key,render_returned=True,peak_process_GiB=draw['peak_bytes']/2**30,
        frame=result['frame'],raster=[result['width'],result['height']],owner=result['owner'],
        reason='DISCARD, concurrent worker state changed',timing_eligible=False))
(p/'memory-only.json').write_text(json.dumps(resource_only,indent=2)+'\n')
doc=['# README 场景在 Mac mini 上的预检','',
     f'**{opened}/6 个工程可打开，{costs}/4 个留出有可用的 Cycles 参考预算，两个大场景的 1 样本试渲均完成，独占复核通过 {pilots}/2。** 只用于安排资源。对这六个文件未运行 NeoBlender、未导出图像、未按内容调参。','',
     'Mac mini M4 Pro，64 GiB 统一内存，Blender 5.3.0（02f0899d78e3），Metal。读取场景库中[散列固定的原件](sources.json)，不启用文件脚本、不保存改动。每项用干净的后台 Blender 进程，在 FIFO 锁内运行。打开时间从读取文件开始，排除进程启动。','',
     '## 文件与内存','',
     '| 场景 | 文件设定尺寸 | 帧 | 打开秒 | 打开峰值 GiB | 外部图像缺失 | 缺失链接库 | 试渲进程峰值 GiB |',
     '|---|---:|---:|---:|---:|---:|---:|---:|']
for r in data:
    key=r['scene']
    doc.append('| '+ ' | '.join([f'[{names[key]}]({key}-open.json)', r['source_wh'],r['frame'],f(r['open_s'],3),f(r['open_peak_GiB']),r['missing_images'],r['missing_links'],f(r['peak_process_GiB'])])+' |')
doc+=['',''.join(missing) or 'Barcelona Pavilion 报告一项外部图像路径缺失。','定稿前要核实该资源是否参与画面，保留相同输入。检查没有自动替换或重映射贴图。','',
     '峰值为 Blender 进程的 ru_maxrss。它不能覆盖全部 Metal 分配、其他进程或 NeoBlender 构建加速结构的峰值。[运行前内存](memory.txt)中空闲页约 17.1 GiB，已有约 904 MiB 交换占用。现阶段只能确认打开和下表实际完成的试渲。尚不能保证 64 GiB 可以跑完两个大场景的全量参考与集成版配对。','',
     '### 兼容性与容量风险','',
     '- Barcelona Pavilion 的图像数据块名为 Mies-BCN_M11.jpg，实际引用 water bump.jpg。检查[原 ZIP 目录](barcelona-inventory.json)只找到前者，不能断定二者可以替代。此次未改文件。','- [Racing car](racing-car-cost.log) 的 Agfa Agfacolor Vista 400 外观在本机不可用，Blender 自动设为 None。原文件另有旧版界面区域警告。定稿前需记录两端实际使用的色彩变换。','- [Scanlands](scanlands-cost.log) 的两次试算都报告材质闭包数量 77 超过 Cycles 上限 64，需在最终版核验实际着色一致性。','- [Spring](spring-cost.log) 的四项毛发可见性驱动警告出现在禁用文件脚本的加载模式下。当前只验证能打开和完成一次渲染，未验证动画与源文件的完全一致性。','',
     f"两项大场景均在 64 GiB 本机完成一次 Cycles 样本，无内存不足错误。Spring 和 [Junk Shop](junk-shop-cost.log) 的进程峰值分别约为 {resource_only[0]['peak_process_GiB']:.2f} 和 {resource_only[1]['peak_process_GiB']:.2f} GiB。两次都有常驻 Blender 状态变化，整组计时与画面均作废。这里只保留[进程资源观测](memory-only.json)，未在表中采信其性能。下一轮要同时观察系统内存压力、交换和集成版构建峰值。",'',
     '## 参考预算','',
     '| 场景 | 实际试渲尺寸 | 每次样本 | 首次秒 | 第二次秒 | 512 样本排期粗估，秒 |',
     '|---|---:|---:|---:|---:|---:|']
for r in data:
    k=r['scene']
    label=f"[{names[k]}]({k}-cost.json)" if r['first_s'] else names[k]
    doc.append('| '+' | '.join([label,r['pilot_wh'] or '—',r['spp'] or '—', f(r['first_s'],3),f(r['warm_s'],3),f(r['planning_512_s'],1)])+' |')
doc+=['','四项留出统一按原比例适配 1920 × 1080 边界。保留文件的反弹、钳制和光泽过滤。禁用降噪、自适应、合成与序列编辑，固定两个独立种子，每次 16 样本。只检查 Cycles 渲染是否完成，不检查画面。原文件含合成节点时，定稿仍须明确两端共同的取图位置。','',
     f"四张单份 512 样本参考合计粗估 {sum(float(r['planning_512_s']) for r in data if r['planning_512_s']):.1f} 秒。实际分票要给场景加载、临时文件写入和安全退出留时间。只按单份计，独立参考的第二组另计。",'',
     '512 样本只作容量规划，按首次 16 样本秒数加 31 次热态 16 样本秒数估计。不含排队、打开、写盘及交叉核验，分段重启会另有开销。未实测 512 样本，不用于任何性能倍数或认证。大场景各试 1 样本，只检查内存和加载，未据此推算完整耗时。空白项没有有效样本。','',
     '最初 Barcelona Pavilion 的一组预估因其他 Blender 进程的状态变化作废，保留在[隔离目录](../discarded/32846-open/barcelona-pavilion-cost.log)。表中数值来自随后一次有独立回执的完整预检。','',
     '[原始统计](cost.csv) · [回执校验](checksums.csv) · [预检脚本](open_cycles.py) · [定稿要求](../../../neoblender-readme-renderer/定稿要的数据.md)']
(p/'REPORT.md').write_text('\n'.join(doc).replace('](../../../neoblender-readme-renderer/','](../../../../neoblender-readme-renderer/')+'\n')
