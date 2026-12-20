"""Summarize controls, high-budget checks and deletions without filtering out failed cases."""
import argparse
import json
from pathlib import Path

from summarize import write, summary
from fixtures_fuzz import check_regressions
from fuzz_figures import sheet, CAPTIONS


def data(path, name):
    return json.loads((path/(name+".json")).read_text())


def comparison(path, after, prefix="", before="before", stage=None):
    versions = dict(before=before, after=after)
    if stage:
        versions["intermediate"] = stage
    tables={label:data(path/b, "scores") for label,b in versions.items()}
    scenes=data(path,"recipes")
    if any(set(table)!=set(scenes) for table in tables.values()):
        raise ValueError("missing scores in "+str(path))
    output={}
    for k,v in scenes.items():
        row=dict(case=prefix+k, family=v["family"], units=v["units"], width=v["w"], spp=v["spp"])
        for kind,table in tables.items():
            r=table[k]
            row.update({kind+"_"+key:r.get(key,"") for key in
                        ("neo","cycles","delta_pct","nrmse_pct","neo_half_error_pct","cycles_half_error_pct")})
            row[kind+"_status"]=summary(r)
        output[k]=row
    return output


def reduced(path, after):
    groups=data(path,"groups")
    comparisons=comparison(path,after)
    for case, result in data(path,"minimal").items():
        best=result.get("best",result["original"])
        yield dict(source=case,search=path.name, result=result["status"],
                   tried=len(groups[case]), signature=result.get("signature",""),
                   removed=json.dumps(result.get("removed",[])), cosine=result.get("cosine",""),
                   **comparisons[best])


def main(root, out, after):
    out.mkdir(parents=True,exist_ok=True)
    controls=root/"regression"
    check_regressions(data(controls/after,"scores"),CAPTIONS)
    write(out/"controls.csv",list(comparison(controls,after).values()))
    records=[]
    for name in ("reduced","extra"):
        path=root/name
        records.extend(reduced(path,after))
        (out/("minimal-"+name+".json")).write_bytes((path/"minimal.json").read_bytes())
    write(out/"reductions.csv",records)
    high=root/"noise"
    low=root/"pairs/shard-000000"
    first=comparison(low,after)
    final=comparison(high,after,stage="revised")
    rows=[]
    for name,row in final.items():
        if name in first:
            a,b=data(low,"recipes")[name], data(high,"recipes")[name]
            if dict(a,spp=b["spp"])!=b or b["spp"]<=a["spp"]:
                raise ValueError("not an equal-scene higher-budget pair")
            row.update({"screen_"+k:v for k,v in first[name].items() if k.startswith("after_")})
        rows.append(row)
    write(out/"high.csv",rows)
    for name,group,title in (("lighting",list(CAPTIONS)[:6],"Light transport"),
                             ("world",list(CAPTIONS)[6:],"Materials, optics and the environment")):
        sheet(controls,out/(name+".png"),"before",after,{k:CAPTIONS[k] for k in group},title)
    if after=="split" and (root/"retest/split/scores.json").exists():
        from retest import export
        export(root/"retest",out/"retest.csv")
        sheet(root/"retest",out/"retest.png","before",after,{
            "r7993":"Coat on|original scene",
            "r7993_bare":"Coat off|same substrate",
            "r9768":"Coat on|original scene",
            "r9768_bare":"Coat off|same substrate",
            "r7503":"Transmission|high variance",
            "h58":"Holdout|shallow focus",
        },"Follow-up   /   equal settings at 16× the samples")
    material_sheets(high,out,after)
    sheet(root/"hold/shard-000000",out/"holdout.png","before",after,{
        "r86":"Rough metal|tiny emitters",
        "r36":"Coat|sun illumination",
        "r84":"Transmission|and glass",
        "r126":"Glass|sphere and points",
        "r58":"Lost pass|shallow focus",
    },"Holdout   /   seed 911407 at 1,024 spp per seed")
    minimized=data(root/"extra","minimal")
    titles={"r315":"Macro|close focus","r144":"Metal|uniform world",
            "r311":"Glass|one sun, no floor"}
    sheet(root/"extra",out/"minimal.png","before",after,
          {minimized[k]["best"]:k+"  /  "+v for k,v in titles.items()},
          "Minimal scenes found by deletion")


def material_sheets(high,out,after):
    sheet(high,out/"materials.png","before",after,{
        "alloy":"Tinted metal|white world",
        "alloy_white":"White metal|control",
        "r144":"Rough metal|box",
        "r199":"Rough metal|octahedron",
        "glass_front":"Rough glass|front lighting",
        "glass_back":"Rough glass|back lighting",
        "r279":"Rough glass|octahedron",
    },"Multiple scattering at 2,048 spp per seed")
    sheet(high,out/"remaining.png","before",after,{
        "r311":"Rough glass|HDR world",
        "r343":"Rough glass|finite aperture",
        "r118":"Glass, coverage|and volume",
        "r206":"Clear coat|thin slab",
        "r113":"Transmission|isolated highlight",
        "r324":"Transmission|high variance",
    },"Remaining differences at 2,048 spp per seed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--after",required=True)
    args=p.parse_args()
    main(args.root,args.out,args.after)
