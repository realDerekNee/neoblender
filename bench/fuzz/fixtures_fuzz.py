"""Fixed paired regressions for physics-audit, plus controls which should not move."""
import argparse
import json
from pathlib import Path

from paired import collect, prepare, run
from scenes import generate, FAMILIES, convert, mat, plane, scene


def check_regressions(scores, required):
    if set(scores) != set(required):
        raise ValueError("missing or extra regression cases")
    failures = [k for k,r in scores.items() if not r["passed"] or not r["spatial_passed"]]
    if failures:
        raise ValueError(f"regression gates failed for {failures}")


def regression_cases():
    cases = {}
    for i, family in enumerate(FAMILIES):
        v = generate(i*5, family=family, minimal=True)
        if family == "wide_sun":
            v["lights"][0]["kind"]["angle_deg"] = 120.
        elif family == "stripe":
            v["world"]["hdri_rotation_deg"] = 11.25
        elif family == "pin":
            v["lights"][0]["kind"]["size"] = [.002, .002]
        elif family == "emit_mix":
            v["objects"]["lamp"]["material"]["alpha"] = .2
        cases[family] = v
    import copy
    pin = copy.deepcopy(cases["pin"])
    pin["lights"][0]["kind"]["size"] = [.0005, .0005]
    cases["subpixel"] = pin
    rgbe = copy.deepcopy(cases["stripe"])
    rgbe["world"].update(pattern="primary",hdri_rotation_deg=0.)
    cases["rgbe"] = rgbe
    for unit in ("millimeters", "meters"):
        # The infinite medium must extinguish green/blue even in a
        # very thin volume. Red has zero extinction.
        v = scene(dict(p=plane(3, mat(0))), [], env=1.)
        v["world"].update(fog_color=[0., .8, 1.], fog_density=.0005, fog_anisotropy=0.)
        v.update(index=-1, family="mist")
        cases["mist_"+unit] = convert(v, unit)
    return cases


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--probes", nargs="+", default=["before", "fixed"])
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--spp", type=int, default=512)
    p.add_argument("--device", default="metal", choices=("metal", "cpu"))
    p.add_argument("--enforce", action="store_true", help="Require the last probe to pass both gates on every case")
    args = p.parse_args()
    recipes = {k:dict(v,w=args.width,h=args.width,spp=args.spp) for k,v in regression_cases().items()}
    prepare(args.out, recipes)
    run(args.out, args.probes, device=args.device)
    for b in args.probes:
        scores = collect(args.out, json.loads((args.out/"recipes.json").read_text()), b)
        for k, r in scores.items():
            print(b, k, r["neo"], r["cycles"], r.get("delta_pct"), r.get("nrmse_pct"))
    if args.enforce:
        check_regressions(scores, recipes)
