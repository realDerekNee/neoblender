"""Rebuild the R6 product sample from films and flag any missing 1024-spp follow-up."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from cohort import group
from paired import HERE, digest, np
from product import selection
from repeat import read
from review2 import write
from review3 import breakdown, decisions, load_panel
from summarize import tags


def validate_control(path, probe):
    counts = Counter()
    reference = digest(HERE/"reference.py")
    for shard in sorted(path.glob("shard-*")):
        primary, off = shard/"product6", shard/"control6"
        for root in (primary,off):
            if (root/"reference.sha").read_text() != reference:
                raise ValueError("changed Cycles reference")
        cases = read(primary/"plan.json")["cases"]
        for name in cases:
            frame = name+".f32"
            counts["frames"] += 1
            for folder, key in ((probe,"neo"),("", "cycles")):
                a,b = (primary/folder/frame).read_bytes(),(off/folder/frame).read_bytes()
                if a != b:
                    counts[key] += 1
                    peak = float(np.max(np.abs(np.frombuffer(a,"<f4")-np.frombuffer(b,"<f4"))))
                    counts[key+"_max"] = max(counts[key+"_max"],peak)
    return counts


def frozen(population, rows):
    if (set(population) != {f"r{i}" for i in range(12000)}
            or any(v["campaign"]!=20261220 for v,_ in population.values())
            or selection(population) != {k:v for k,(v,_) in rows.items()}):
        raise ValueError("different sample")


def differences(rows, previous):
    with previous.open() as f:
        old = {v["case"]:v for v in csv.DictReader(f)}
    if old.keys() != {r["case"] for r in rows}:
        raise ValueError("mismatched comparison")
    for r in rows:
        v = old[r["case"]]
        if any(v[k]!=str(r[k]) for k in ("node","unit","index","seed","lights","shape")):
            raise ValueError("different recipes")
        yield dict(case=r["case"],node=r["node"],unit=r["unit"],r5=v["final"],r6=r["final"],
                   r5_spp=v["spp"],r6_spp=r["spp"],r5_nrmse=v["nrmse_pct"],r6_nrmse=r["nrmse_pct"])


def stratify(low, rows):
    # The two highest roughness choices in scenes.py. Include secondary
    # objects and assign each draw once, even when several nodes qualify.
    bins = {k:Counter() for k in ("glass","transmission","metal","other")}
    for r in rows:
        v=low[r["case"]][0]
        nodes={o.get("node") for o in v["objects"].values()
               if o["material"]["roughness"] in (.78,.94)}
        key=next((k for k in ("glass","transmission","metal") if k in nodes),"other")
        bins[key][r["final"]]+=1
    return [dict(node=k,n=sum(c.values()),passed=c["pass"],strong=c["strong"],
                 noise=c["resample"],dark=c["black-both"],one_black=c["black-one"])
            for k,c in bins.items()]


def main(source, root, out, probe, previous=None, screen=False):
    p=root/"product"
    population,_=load_panel(source/"open","shortgap")
    low,version=load_panel(p/"screen",probe,profile="product6",verify=True)
    frozen(population,low)
    controls=validate_control(p/"screen",probe)
    out.mkdir(parents=True,exist_ok=True)
    raw=Counter(group(v) for _,v in low.values())
    print("64 spp",raw,controls,flush=True)
    if screen:
        write(out/"screen.csv",[dict(case=k,**tags(v),screen=group(s),spp=v["spp"])
                                for k,(v,s) in low.items()])
        return
    high,check=load_panel(p/"retry",probe,profile="product6",verify=True)
    rows=list(decisions(low,high))
    if not rows or (high and check!=version):
        raise ValueError("different screen and follow-up kernels")
    for key,value in validate_control(p/"retry",probe).items():
        if key.endswith("_max"):
            controls[key] = max(controls[key],value)
        else:
            controls[key] += value
    groups=list(breakdown(rows))
    print("two-stage",groups[0],controls,flush=True)
    write(out/"product.csv",rows)
    write(out/"groups.csv",groups)
    residuals=sorted((r for r in rows if r["final"]!="pass"),
                     key=lambda r:(r["final"]!="strong",-float(r["nrmse_pct"] or 0)))
    write(out/"failures.csv",residuals)
    write(out/"roughness.csv",stratify(low,rows))
    cases={r["case"]:high[r["case"]][0] for r in residuals if r["final"]=="strong"}
    (out/"strong.json").write_text(json.dumps(cases,indent=2,allow_nan=False)+"\n")
    summary=groups[0]
    revision,binary=next(iter(version))
    n=summary["n"]
    table=[]
    for x in sorted((g for g in groups if g["subset"].startswith("node/")),
                    key=lambda r:(-r["final_strong"],-r["final_resample"],r["subset"])):
        table.append('| {node} | {n} | {screen_pass} | {retested} | {final_pass} | {final_resample} | {final_strong} | {final_black-both} | {final_black-one} |'.format(node=x["subset"][5:],**x))
    summary_row='| 总计 | {n} | {screen_pass} | {retested} | {final_pass} | {final_resample} | {final_strong} | {final_black-both} | {final_black-one} |'.format(**summary)
    lines=[
        "# NeoBlender · 物理审查 R6 移植后的产品默认档",
        "",
        f'**二阶段通过 {summary["final_pass"]:,}/{n:,}（{summary["final_pct"]:.2f}%）。** '
        f'剔除 {summary["final_black-both"]} 个双黑后为 {summary["final_excl_double_black_pct"]:.2f}%。'
        f'初筛未过的 {len(high)} 景已全部复采，每个种子 1,024 样本，复判只取高采样结果。初筛通过的场景保留原判。',
        "",
        "## 按主材质核对",
        "",
        "| 主材质 | 抽样 | 初筛通过 | 复采 | 最终通过 | 接近噪声仍未过 | 明显偏差 | 双黑 | 单侧黑 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|", *table, summary_row,
        "",
        f'原始 16×16、64 spp 筛查通过 {raw["pass"]}，接近噪声 {raw["resample"]}，明显偏差 {raw["strong"]}，双黑 {raw["black-both"]}，单侧黑 {raw["black-one"]}。'
        '主材质用于定位优先级，不能单凭主材质推断像素误差的来源。',
        "",
        "[逐景结论](product.csv) · [分组与迁移](groups.csv) · [未过清单](failures.csv) · [移植与复现](USAGE.md)",
        "",
        "## 设置与证据",
        "",
        f'渲染代码 `{revision[:8]}`。产品档不注入 NB 开关，直接和间接钳位均为 0，光泽过滤 0，光泽上限 8。两端均关闭自适应与降噪，按原始线性 RGB 判定。主样本沿用上一批无放回抽样和两种子。物理参考档和方向性材质诊断都单独统计。',
        "",
        f'相同 Cycles 参数独立执行两次，Neo 对照进程显式设置 `NB_PHYSICS_UNCLAMPED=1`。共比对 {controls["frames"]:,} 对种子及快门子帧，与对照逐字节不同的文件数为 Neo {controls["neo"]}、Cycles {controls["cycles"]}。'
        f'最大单通道绝对差分别为 {controls["neo_max"]:.4g}、{controls["cycles_max"]:.4g}，全批最高钳位损失差 {max(float(r["clip_gap_pp"] or 0) for r in rows):.4g} 个百分点。'
        '每个有效场景均要求均值偏差不超过 2%，空间 NRMSE 不超过 6%，钳位损失差不超过 1 个百分点。未过且空间误差大于两端种子半差合成值 1.6 倍的有效场景优先排查。',
        "",
        f'探针 SHA-256 为 `{binary}`。']
    strong=[r for r in residuals if r["final"]=="strong"]
    if strong:
        lines.extend(["","## 明显偏差的前十个场景","",
                      "按空间误差排序，均为每种子 1,024 样本。负号表示 Neo 的均值偏低。","",
                      "| 场景 | 主材质 | 粗糙度 | 灯 | 均值偏差 | 空间 NRMSE |",
                      "|---|---|---:|---|---:|---:|"])
        for r in strong[:10]:
            lines.append(f'| {r["case"]} | {r["node"]} | {r["roughness"]} | {r["lights"]} | '
                         f'{float(r["delta_pct"]):+.2f}% | {float(r["nrmse_pct"]):.2f}% |')
    if previous:
        diff=list(differences(rows,previous))
        write(out/"change.csv",diff)
        gains=sum(r["r5"]!="pass" and r["r6"]=="pass" for r in diff)
        losses=sum(r["r5"]=="pass" and r["r6"]!="pass" for r in diff)
        old=sum(r["r5"]=="pass" for r in diff)
        lines += ["","## 相同场景在两套默认设置下的结果","",
                  f'已修复单位偏差的 R5 通过 {old} 景，R6 通过 {summary["final_pass"]} 景。新增通过 {gains}，失去 {losses}。两版各自与同设置的 Cycles 比较，参考图、材质模型和路径预算同时变化，不能把差值归给单个补丁。[同场景对照](change.csv)']
        by_node=[]
        for node in sorted({r["node"] for r in diff}):
            sample=[r for r in diff if r["node"]==node]
            by_node.append(dict(node=node,n=len(sample),
                           old_pass=sum(r["r5"]=="pass" for r in sample),
                           new_pass=sum(r["r6"]=="pass" for r in sample),
                           gained=sum(r["r5"]!="pass" and r["r6"]=="pass" for r in sample),
                           lost=sum(r["r5"]=="pass" and r["r6"]!="pass" for r in sample)))
        write(out/"change-nodes.csv",by_node)
        lines.extend(["","[各主材质得失](change-nodes.csv)"])
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--probe",default="product6")
    p.add_argument("--previous",type=Path)
    p.add_argument("--screen",action="store_true")
    a=p.parse_args()
    main(a.source,a.root,a.out,a.probe,a.previous,a.screen)
