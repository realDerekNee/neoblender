"""Original size review: clipped highlights, low contrast floor and gemstone reflection."""
from round_seven import root, out, read, criteria, csvfile
from seven_sheets import baseline
from sheets import sheet, text, ink, muted, gold, teal, openpng


def ring():
    q = {r['tag']:r for r in read(root/"quality.csv") if r["scene"]=="ring" and r["w"]=="1920"}
    suffix = "studio.t.l.j.x.c.thin.a2.plane-r7delta-"
    columns = [(None,"固定 8192"),("tier1536","自适应 1536"),
               (suffix+"1792-9-42-1","1792 / 0.009"),(suffix+"1536-9-42-1","1536 / 0.009"),
               (suffix+"1536-10-42-1","1536 / 0.010")]
    crops = [(755,92),(718,740),(520,827),(1590-155,826)]
    canvas, d = sheet(2220,1280)
    text(d,(36,22),"钻戒     /     原尺寸比较",33,ink,True)
    text(d,(36,82),"从上到下依次为切面、戒圈、暗部、桌面高光。最后两档保留 SSIM 差值，单列供目检。",22,muted)
    for i,(tag,title) in enumerate(columns):
        x=35+i*432
        r=q[tag] if tag else None
        src=openpng(out/(r["png"] if r else q["tier1536"]["ref"]))
        text(d,(x,146),("Cycles   " if i<2 else "Neo   ")+title,22,gold if i==1 else teal if i==2 else ink,True)
        desc="固定独立种子" if i==0 else "R6 产品参数" if i==1 else f'{float(q["tier1536"]["first_ms"])/float(r["first_ms"]):.2f}×   ΔSSIM {float(r["ssim"])-float(q["tier1536"]["ssim"]):+.7f}'
        text(d,(x,190),desc,20,muted)
        for j,(u,v) in enumerate(crops):
            canvas.paste(src.crop((u,v,u+414,v+244)),(x,236+254*j))
    canvas.save(root/"ring-native.png")


def stages():
    q=read(root/"profile.csv")
    rows=[]
    def picks(path):
        return {r["scene"]:r for r in read(root/path)
                if r["w"]=="1920" and r["control"].startswith("tier")}
    before, after = picks("summary.csv"), picks("ported.csv")
    for name,original in baseline.items():
        entries = [("r6", original)]
        for mode,films in (("pre",before), ("ported",after)):
            if name in films:
                entries.append((mode,films[name]["tag"]))
        for mode,tag in entries:
            r=next((v for v in q if v["tag"]==tag and v["scene"]==name and v["w"]=="1920"),None)
            if r is None and mode=="r6":
                continue
            assert r is not None
            # Some substeps overlap. The gap uses actual wall time, never
            # a sum of individual stage stamps or an estimated warm run.
            budget = round(float(after[name]["cy_ms"])/10, 3) if name in after else ""
            gap = round(float(r["first_ms"])-budget, 3) if budget!="" else ""
            rows.append(dict(version=mode, budget_ms=budget, over_ms=gap,
                        **{k:r[k] for k in ("scene","tag","first_ms","cpu_bvh_ms","metal_AS_ms","metal_init_ms",
                        "metal_library_ms","eye_pso_ms","photon_pre_ms","gpu_walk_ms","aux_guide_ms","denoise_ms",
                        "readback_ms","mean_spp","ns_per_sample","kernel_pct")}))
    csvfile(root/"selected-profile.csv",rows)


if __name__=="__main__":
    ring()
    stages()
