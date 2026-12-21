"""Create the per-seed appendix from the signed frame rows."""
from build import J,E,get

def main():
    records=get(E/"results.json")
    out=["# R15 · 按种子列出的香水成片", "",
         "同一票内共享 Cycles 对照，每张只列一次。局部 ±2% 单独检查 Neo 瓶内暗区。噪声为相对 8192 参考的线性残差。首帧和热帧单位都是毫秒。", ""]
    for name,title in (("fresh","新八颗"),("primary","原三颗"),("extra","追加五颗"),("high","加样对照")):
        signed={r["tag"]:r for r in get(E/(name+".json"))}
        rows=[r for r in records if r["ticket"]==name]
        assert list(signed)==[r["tag"] for r in rows]
        label={"base":"冻结","guard":"候选","cycles":"Cycles"}
        out.extend([f"## {title} · FIFO {rows and signed[rows[0]['tag']]['owner']}","",
            "| 版本 | 种子 | 上限 | 瓶内偏差 | 局部 ±2% | 瓶内噪声 | 右缘噪声 | 倒影噪声 | 整图噪声 | 整图偏差 | 首帧 | 热帧 |",
            "|---|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in rows:
            noise=" | ".join(f"{r[k]['noise_pct']:.3f}%" for k in ("dark","right","reflection","full"))
            bias=r["dark"]["bias_pct"]
            local="—" if r["label"]=="cycles" else ("通过" if abs(bias)<=2 else "超出")
            first=signed[r["tag"]]["row"]["first_ms"]
            out.append(f"| {label[r['label']]} | {r['seed']} | {r['cap']} | {bias:+.2f}% | {local} | {noise} | {r['full']['bias_pct']:+.3f}% | {first:.2f} | {r['warm']:.2f} |")
        out.append("")
    out.append("[回到报告](REPORT.md) · [原始结果](evidence/results.json)")
    (J/"SEEDS.md").write_text("\n".join(out)+"\n")

if __name__=="__main__":
    main()
