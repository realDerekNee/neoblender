"""Plot R2 linear RGB evidence next to the frozen R1 and Cycles images."""
import argparse
from pathlib import Path

from fuzz_figures import sheet
from repeat import read


def figures(base, out):
    out.mkdir(parents=True, exist_ok=True)
    def panel(group, name, names, title):
        sheet(base/group, out/(name+".png"), "split", "shortgap", names, title)
    panel("pilot/noise", "glass", {
        "glass_front":"Rough glass|front light",
        "glass_back":"Rough glass|back light",
        "r311":"Closed glass box|sun + two areas",
        "r343":"Closed glass box|point + sun",
        "r118":"Closed glass box|point light",
    }, "Rough glass   /   single interface and closed boxes")
    panel("interfaces", "surfaces", {
        "coat_0_24":"Base only|roughness 0.24",
        "coat_50_24":"Half coat|roughness 0.24",
        "coat_100_24":"Full coat|roughness 0.24",
        "coat_100_0":"Full coat|smooth base",
        "smooth_glass":"Smooth glass|point source",
        "smooth_principled":"Smooth dielectric|point source",
    }, "Isolating the coat and the smooth limit")
    panel("pilot/retest", "coat", {
        "r7993":"Coat on|motion blur",
        "r7993_bare":"Same scene|coat off",
        "r3633":"Coat on|point light",
        "r3633_bare":"Same scene|coat off",
        "r9768":"Coat on|high variance",
        "r9768_bare":"Same scene|coat off",
    }, "Clearcoat   /   paired removal of the top layer")
    panel("pilot/noise", "furnace", {"alloy":"Tinted conductor|roughness 0.94",
                                      "alloy_white":"White conductor|roughness 0.94"},
          "Conductor   /   white furnace")
    panel("pilot/retest", "metal", {"r3152":"Rough metal|point light",
                                     "r4779":"Rough metal|sun + area",
                                     "r9708":"Rough metal|regression",
                                     "r1648":"Mirror metal|glass neighbour"},
          "Conductor   /   directional response")
    if (base/"flux"/"shortgap"/"scores.json").exists():
        panel("flux", "diagonal", {
            "enter_16":"Entering|cosine 0.718",
            "exit_16":"Exiting|cosine 0.718",
            "exit_0":"Exiting|cosine 0.125",
            "exit_31":"Exiting|cosine 0.992",
        }, "Two triangles   /   investigating the diagonal")
    if (base/"coat-tail"/"shortgap"/"scores.json").exists():
        names = {k: ("Coat off" if k.endswith("_bare") else "Coat on") + "|increased samples"
                 for k in read(base/"coat-tail"/"recipes.json") if not k.startswith("ind")}
        panel("coat-tail", "coat-tail", names, "Clearcoat   /   the two remaining pairs")
        panel("coat-tail", "ind431", {
            "ind431":"Original|more samples",
            "ind431_bare":"No coat|base intact",
            "ind431_opaque":"No transparency|alpha 1",
            "ind431_rough":"Rougher base|roughness 0.24",
            "ind431_clear":"No fog|HDRI retained",
        }, "Independent draw 431   /   one change at a time")
    if (base/"boundary"/"shortgap"/"scores.json").exists():
        panel("boundary", "exit", {
            "exit_front_150_94_71":"Inside reflection|IOR 1.5, cosine 0.71",
            "exit_back_150_94_71":"Inside refraction|IOR 1.5, cosine 0.71",
            "closed_r43":"Glass slab|closed",
            "open_r43":"Glass slab|facing surfaces",
            "control_r43":"Closed again|roughness 0.24",
        }, "Glass   /   crossing the second boundary")
    sheet(base/"closeup", out/"units.png", "balanced", "shortgap", {
        "r4604_millimeters":"Large face|short bounce",
        "r4604_meters":"Same geometry|metre control",
        "r6148_millimeters":"Short bounce|second scene",
        "r8887_millimeters":"Short bounce|third scene",
        "r2982_millimeters":"Short bounce|fourth scene",
    }, "Source triangle exclusion   /   matched physical scale")
    if (base/"reduced"/"minimal.json").exists():
        names = {r["best"]:k+"   /   "+r["recipe"]["objects"].get("hero", {}).get("node","other")+
                 "|"+str(r["trials"])+" trials" for k, r in read(base/"reduced"/"minimal.json").items()
                 if r["status"] == "minimal"}
        if names:
            panel("reduced", "minimal", names, "Minimal reproducers   /   exhaustive deletions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    figures(args.root, args.out)
