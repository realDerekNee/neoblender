"""Collate the four complete runs. Validate all image manifests before distribution."""
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
import csv,json,shutil,os
from prepare import WORK,draw,sha
from cohort_report import OUT,write
from PIL import Image
import io

NAMES={"glass":"玻璃","transmission":"Principled 透射","coat":"清漆","principled":"Principled",
       "metal":"金属","mix":"混合","diffuse":"漫反射","sss":"次表面散射"}
LABEL={"pass":"通过","resample":"接近噪声","strong":"明显偏差","black-both":"双黑","black-one":"单黑"}

def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def match(key,corrected=False):
    p=(OUT/"corrected" if corrected else OUT)
    r=list(rows(p/f"{key}.csv"))
    info=json.loads((p/f"{key}.json").read_text())
    assert len(r)==len(set(i["case"] for i in r))==1000
    assert info["todo"]==info["missing"]==0
    assert not info["changed_black"]
    assert set(v["node"] for v in r)==NAMES.keys()
    assert len([v for v in r if v["old_"+key]=="pass"])=={"r5":974,"r6":901}[key]
    assert all(i["final"]=="1" and (i["spp"]=="64")== (i["screen"]=="pass") for i in r)
    assert all(i["status"] in LABEL for i in r)
    f=info["final"]
    assert f["usable"]+f["black_both"]==len(r)
    assert f["passed"]+f["strong"]+f["near_noise"]+f["black_one"]==f["usable"]
    failed={v["image"]:v for v in r if v["status"]!="pass"}
    assert not any(v["image"] for v in r if v["status"]=="pass")
    with ZipFile(p/f"{key}-failed.zip") as z:
        assert {v for v in z.namelist() if v.endswith(".png")}==set(failed)
        for path in failed:
            with Image.open(io.BytesIO(z.read(path))) as im:
                assert im.size==(384,128)
                im.verify()
    assert info["signature"]["renderer"].startswith("9536ff2d" if corrected else "168d461f")
    return r,info

def gallery(p,key,r,rev,recipes):
    failed=[v for v in r if v["status"] not in ("pass","black-both")]
    black=[v["case"] for v in r if v["status"]=="black-both"]
    s=[f"# {rev} · {key.upper()} 设置 · {len(failed)} 景未过",
       "图中从左到右为 Cycles、Metal 和 4 倍绝对差。每景三栏共用曝光与显示曲线，跨景亮度不可直接比较。原始评分使用线性数据。\n",
       "主材质根据中心物体分组。粗玻璃一栏同时检查侧面物体。粗糙度限于 0.78 和 0.94 两档。接近噪声的景仍算未过。\n"]
    for typ in ("strong","resample","black-one"):
        batch=[v for v in failed if v["status"]==typ]
        if not batch: continue
        s.extend([f"## {LABEL[typ]} · {len(batch)} 景\n",
                  "|编号|主材质|粗玻璃|能量|NRMSE|钳制差 pp|Cycles、Metal、差值|",
                  "|---|---|---|---:|---:|---:|---|"])
        for v in sorted(batch,key=lambda r:(r["node"],-abs(float(r["delta_pct"] or 0)))):
            g=[("主" if k=="hero" else "侧")+str(o["material"]["roughness"])
               for k,o in recipes[v["case"]]["objects"].items()
               if o.get("node")=="glass" and o["material"]["roughness"] in (0.78,0.94)]
            m="|".join(f"{float(v[k]):+.2f}%" if k=="delta_pct" else
                       f"{float(v[k]):.2f}%" if k=="nrmse_pct" else f"{float(v[k]):.3f}"
                       for k in ("delta_pct","nrmse_pct","clip_gap_pp")) if v["delta_pct"] else "—|—|—"
            s.append(f'|{v["case"]}|{NAMES[v["node"]]}|{"、".join(g) or "—"}|{m}|![{v["case"]}]({v["image"]})|')
        s.append("")
    s.extend([f"## 双黑 · {len(black)} 景\n","双方均无可用亮度分母。这些景未计入可比通过率。\n","、".join(black)])
    (p/f"{key}-gallery.md").write_text("\n".join(s)+"\n")

def verify_pair(key, a, b, info, newinfo):
    # Only compare like for like. Passing screen images have no high-spp partner.
    paths = [WORK/"batches", WORK/"corrected/batches"]
    for path, metadata in zip(paths, (info,newinfo)):
        assert sorted(sha(f) for f in (path/key).glob("*/*.json")) == sorted(
            r["digest"] for r in metadata["receipts"])
    for field in ("generator", "seeds", "prepare.py", "instrument.rs", "scenes.py",
                  "reference.py", "paired.py", "accept.py"):
        assert info["signature"][field] == newinfo["signature"][field]
    for stage in ("screen","retry"):
        data = [{r["case"]: r for f in (path/key/stage).glob("*.json")
                for r in json.loads(f.read_text())["rows"]} for path in paths]
        old, new = data
        shared = old.keys() & new.keys()
        if stage=="screen":
            assert set(shared)=={r["case"] for r in a}=={r["case"] for r in b}
        equal = sum(old[k]["cycles_digest"]==new[k]["cycles_digest"] for k in shared)
        assert equal == len(shared), (key, stage, equal, len(shared))
        yield dict(settings=key, stage=stage, r8=len(old), r9=len(new),
                   paired=len(shared), same_cycles_and_control=equal,
                   same_metal_and_control=sum(old[k]["neo_digest"]==new[k]["neo_digest"] for k in shared),
                   gained=sum(old[k]["status"]!="pass" and new[k]["status"]=="pass" for k in shared),
                   lost=sum(old[k]["status"]=="pass" and new[k]["status"]!="pass" for k in shared))


def collect():
    recipes=draw()
    summary=[]
    groups=[]
    flips=[]
    pairs=[]
    for key in ("r5","r6"):
        original,info=match(key)
        newer,newinfo=match(key,True)
        assert [r["case"] for r in original]==[r["case"] for r in newer]==list(recipes)
        pairs.extend(verify_pair(key,original,newer,info,newinfo))
        for rev,items,meta in (("R8",original,info),("R9",newer,newinfo)):
            f=meta["final"]
            assert f["black_one"]==0
            updated=[r for r in items if r["spp"]=="1024"]
            assert len(updated)==1000-meta["screen"]["passed"]
            glass=lambda r:[o["material"]["roughness"] for o in recipes[r["case"]]["objects"].values()
                            if o.get("node")=="glass" and o["material"]["roughness"] in (.78,.94)]
            strong=[r for r in items if r["status"]=="strong"]
            summary.append(dict(version=rev,settings=key,first=meta["screen"]["passed"],
                            retried=len(updated),**f,full_pct=f["passed"]/10.,
                            strong_rough_glass=sum(bool(glass(r)) for r in strong),
                            strong_dark=sum(float(r["delta_pct"])<0 for r in strong),
                            strong_fine=sum(r["old_r6"]=="strong" and r["status"]=="pass" for r in items),
                            lost_vs_history=len(meta["old_pass_to_fail"]),won_vs_history=len(meta["fail_to_pass"])))
            for node in NAMES:
                group=[r for r in items if r["node"]==node]
                cnt=Counter(v["status"] for v in group)
                failed=[v for v in group if v["status"] in ("strong","resample")]
                assert all(abs(float(r["delta_pct"]))>2 or float(r["nrmse_pct"])>6
                           or float(r["clip_gap_pp"])>1 for r in failed)
                groups.append(dict(version=rev,settings=key,node=node,material=NAMES[node],total=len(group),
                                   valid=len(group)-cnt["black-both"],passed=cnt["pass"],
                                   strong=cnt["strong"],near=cnt["resample"],black=cnt["black-both"],
                                   energy_over_2=sum(abs(float(r["delta_pct"]))>2 for r in failed),
                                   nrmse_over_6=sum(float(r["nrmse_pct"])>6 for r in failed),
                                   clip_gap_over_1pp=sum(float(r["clip_gap_pp"])>1 for r in failed)))
        for a,b in zip(original,newer):
            if a["status"]!=b["status"]:
                flips.append(dict(settings=key,case=a["case"],node=a["node"],old=a["status"],new=b["status"],
                              r8_spp=a["spp"],r9_spp=b["spp"],r8_energy=a["delta_pct"],r9_energy=b["delta_pct"],
                              r8_nrmse=a["nrmse_pct"],r9_nrmse=b["nrmse_pct"],r8_clip=a["clip_gap_pp"],r9_clip=b["clip_gap_pp"]))
    write(OUT/"pairs.csv",pairs)
    write(OUT/"results.csv",summary)
    write(OUT/"materials.csv",groups)
    write(OUT/"flips.csv",flips)
    print(*summary,sep="\n")

def deliver():
    p=Path(os.environ["REP"])
    p.mkdir(exist_ok=True,parents=True)
    shutil.copytree(OUT,p,dirs_exist_ok=True)
    recipes=draw()
    for ver in ("R8","R9"):
        dst=p if ver=="R8" else p/"corrected"
        for key in ("r5","r6"):
            r,_=match(key,ver=="R9")
            gallery(dst,key,r,ver,recipes)
            with ZipFile(dst/f"{key}-failed.zip") as z:
                for v in r:
                    if v["image"] and v["status"]!="black-both":
                        z.extract(v["image"],dst)
    import re
    for md in p.rglob("*.md"):
        for ref in re.findall(r'\]\(([^)]+)\)',md.read_text()):
            if "://" not in ref: assert (md.parent/ref).is_file(), (md,ref)
    print("verified",p)

if __name__=="__main__":
    import sys
    collect()
    if "--deliver" in sys.argv:deliver()
