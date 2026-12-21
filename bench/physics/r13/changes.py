"""Generate a readable change list from the verified, full-precision row table."""
import csv
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
D=HERE/"measurements"
NAMES={"energy":"能量","spatial":"空间","clamp":"钳制"}
EPS=1.e-6


def num(x,sign=False):
    s=float(x)
    if s==0: return "0"
    if abs(s)>=.001: return f"{s:+.4f}" if sign else f"{s:.4f}"
    return f"{s:+.3g}" if sign else f"{s:.3g}"


def fmt(r,k):
    return num(r[k+"_freeze"])+" → "+num(r[k+"_seven"])


def flags(r,field):
    return "、".join(NAMES[k] for k in r[field].split()) or "—"


def severity(r):
    return max(float(r[f+"_abs_change_pp"]) for f in NAMES)


def score(r):
    if r["before"]=="pass":return "均过" if r["after"]=="pass" else "掉线"
    return "**新过**" if r["after"]=="pass" else "均未过"


def supplement(r,k):
    a,b=[float(r[k+"_fresh"+stage]) for stage in ("0","7")]
    return num(abs(b)-abs(a),True)


def final(key,rows):
    out=[]
    r5=key=="r5"
    for r in sorted(rows,key=lambda x:(-severity(x),int(x["case"][1:]))):
        assert r["source"]=="e89f5b49"
        c=[r["case"],r["node"]+" / "+r["side"],r["spp"]]
        if r5:
            c+=[fmt(r,"clamp"),num(r["clamp_abs_change_pp"],True),supplement(r,"clamp")]
        else:
            c+=[fmt(r,"energy"),fmt(r,"spatial"),flags(r,"worse"),supplement(r,"energy"),supplement(r,"spatial")]
        c.append(score(r))
        out.append("| "+" | ".join(map(str,c))+" |")
    return "\n".join(out)


def make(data,records):
    s=["# 逐景变化清单","",
       "每行都是冻结版 → 原七笔。以下两表列出正式预算中任一指标变化超过 0.000001 个百分点的全部场景。按单项误差增量从大到小排序。逐笔重放均定位到第二笔玻璃出口 `e89f5b49`，同景主材质不一定是玻璃。","","能量保留正负号，按绝对值判断好坏。空间是 NRMSE。钳制是降幅差。补种列给出 16 个新种子合图后候选误差绝对值减去冻结版误差绝对值，正数表示变差，单位为百分点。补种不替代正式预算。表内数值已舍入。",
       "","[原始变化表](measurements/changes.csv)还包含微小变化、摘要变化、重跑波动、补种原值和配对标准误。正式结果见 [R5](measurements/main/r5.csv) 和 [R6](measurements/main/r6.csv)。",""]
    for key in ("r5","r6"):
        q=data[key]
        d=q["deltas"]
        rows=[r for r in records if r["profile"]==key and r["stage"]=="final" and r["step"]]
        assert len(rows)==len(d["changed"])
        s+=["## "+key.upper()+" 正式预算","",
            f"共 {len(rows)} 景变化，{len(d['worse'])} 景至少一项变差。列出的变化中有 {sum(r['before']=='pass' for r in rows)} 景在冻结版通过。",""]
        if key=="r5":
            s+=["| 场景 | 主材质 / 侧物体 | 每种子 spp | 钳制差 | 增量 | 补种增量 | 正式判定 |",
                "|---|---|---:|---:|---:|---:|---|"]
        else:
            s+=["| 场景 | 主材质 / 侧物体 | 每种子 spp | 能量 % | 空间 % | 变差项 | 补种能量增量 | 补种空间增量 | 正式判定 |",
                "|---|---|---:|---:|---:|---|---:|---:|---|"]
        s+=[final(key,rows),""]
    s+=["## 提至 1,024 spp 前的初筛","","只列加样前变化超过整理界线的重试景。初筛判定和加样清单与冻结版逐景相同。未加样的景已在上表列入，原始数据的 stage 列用 screen 和 final 区分。","","| 档位 | 场景 | 能量误差增量 | 空间误差增量 | 钳制差增量 | 变差项 |",
        "|---|---|---:|---:|---:|---|"]
    for key in ("r5","r6"):
        rows=[r for r in records if r["profile"]==key and r["stage"]=="screen" and r["step"]]
        assert len(rows)==data[key]["replays"]["screen"]["n"]
        for r in sorted(rows,key=severity,reverse=True):
            assert r["source"]=="e89f5b49"
            s.append("| "+" | ".join([key.upper(),r["case"]]+[num(r[k+"_abs_change_pp"],True) for k in NAMES]+[flags(r,"worse")])+" |")
    s+=["","## 固定项目的全部数值变化","",
        "物理和产品档结果相同的只显示物理档。checks 对照各自的物理参考，cycles 对照 Cycles。scan 中 r 开头的项目属于历史 26 景。增量取误差绝对值之差。","",
        "| 组 | 项目 | 字段 | 冻结版 | 七笔 | 增量 | 发生步骤 |",
        "|---|---|---|---:|---:|---:|---|"]
    for r in data["fixed"]:
        if r["item"].startswith("product/"):
            p=next(a for a in data["fixed"] if a["table"]==r["table"] and a["field"]==r["field"] and
                   a["item"]==r["item"].replace("product/","physics/"))
            assert r["values"]==p["values"] and p["freeze"]==r["freeze"]
            continue
        step="第二笔" if r["steps"]==[2] else "微小波动"
        s.append("| {} | {} | {} | {:.11g} | {:.11g} | {} | {} |".format(
            r["table"],r["item"].split("/")[-1],r["field"],r["freeze"],r["seven"],num(r["error_change"],True),step))
    s+=["","其余固定评分项没有变化。每个版本的九图、45 项、6 项、104 点与历史 26 景均有原始表。见[逐步核验记录](measurements/stages.json)及[汇总](measurements/summary.json)。",""]
    return "\n".join(s)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions required")
    summary=json.loads((D/"summary.json").read_text())
    with (D/"changes.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    (HERE/"CHANGES.md").write_text(make(summary,rows))
