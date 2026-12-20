"""Measure transmitted flux over the projected hemisphere in both directions."""
import argparse
import math
from pathlib import Path
from copy import deepcopy
import statistics

import numpy as np

from interfaces import cases
from paired import collect, prepare, run
from repeat import copy_file, read
import json
from review2 import checked, write

IOR = 1.5
ROUGH = .94
N = 32


def recipes():
    result = {}
    for j in range(N):
        # Equal intervals of mu^2 give equal projected solid angle.
        mu = math.sqrt((j + .5) / N)
        for side in ("enter", "exit"):
            v = cases()["back_150_94_71"]
            v["camera"].update(lens_mm=2000., position=[2.*math.sqrt(1.-mu*mu), 0., 2.*mu])
            if side == "exit":
                hero = v["objects"]["hero"]
                hero["faces"] = [f[::-1] for f in hero["faces"]]
            result[f"{side}_{j}"] = dict(v, spp=1024, w=12, h=12)
    return result


def integral(mu, eta, n=256):
    """Independent midpoint quadrature of the GGX normal distribution.

    Integrate over microfacet normals directly, with a correlated Smith mask.
    No LUT, loss term, angular reweighting or fitting to the captured films.
    Return single-scatter directional albedos R and T.
    """
    a2 = ROUGH**4
    mz = ((np.arange(n)+.5)/n)[:,None]
    phi = ((np.arange(2*n)+.5)*math.pi/n)[None,:]
    mx = np.sqrt(1.-mz*mz)*np.cos(phi)
    ci = np.maximum(0., math.sqrt(1.-mu*mu)*mx + mu*mz)
    ct = np.sqrt(np.maximum(0., 1.-(1.-ci*ci)/eta**2))
    def sqratio(a, b):
        return ((a-b)/np.maximum(a+b, 1e-16))**2
    f = .5*(sqratio(ci, eta*ct)+sqratio(eta*ci, ct))
    D = a2/(math.pi*(1.+(a2-1.)*mz**2)**2)
    def smith(x):
        return .5*(np.sqrt(1.+a2*(1./np.maximum(x,1e-12)**2-1.))-1.)
    def total(power, out):
        visible = (ci > 0.) & (out > 0.)
        return 2.*math.pi*np.mean(np.where(visible, power*D*ci/mu/(1.+smith(mu)+smith(out)), 0.))
    return total(f, 2.*ci*mz-mu), total(1.-f, mu/eta-mz*(ci/eta-ct))


def measure(scores, out):
    rows = []
    for side, eta in [("enter", IOR), ("exit", 1./IOR)]:
        for j in range(N):
            key = f"{side}_{j}"
            mu = math.sqrt((j+.5)/N)
            r, t = integral(mu, eta)
            rows.append(dict(side=side, j=j, mu=mu, R_ss=r, T_ss=t, T_directional=t/(r+t),
                             cycles=scores["shortgap"][key]["cycles"],
                             split=scores["split"][key]["neo"], shortgap=scores["shortgap"][key]["neo"]))
    out.mkdir(parents=True, exist_ok=True)
    write(out/"flux.csv", rows)
    summary = []
    for key in ("T_ss", "T_directional", "cycles", "split", "shortgap"):
        enter, leave = (statistics.mean(r[key] for r in rows if r["side"] == side)
                        for side in ("enter", "exit"))
        summary.append(dict(model=key, enter=enter, exit=leave, ratio=enter/leave,
                            eta_squared=IOR**2, gap_pct=100.*(leave*IOR**2/enter-1.)))
        print(summary[-1])
    write(out/"flux-summary.csv", summary)


def centre_cases():
    """Sample the interior of one facet. Vary one input on the diagonal too."""
    items = recipes()
    original = deepcopy(items["exit_16"])
    for name, v in items.items():
        hero = v["objects"]["hero"]
        hero["vertices"] = [[-50., -50., 0.], [50., -50., 0.], [0., 50., 0.]]
        hero["faces"] = [[0, 1, 2] if name.startswith("enter") else [2, 1, 0]]
    for n in (8, 12, 16, 24):
        items[f"width_{n}"] = dict(original, w=n, h=n)
    for lens in (160, 500, 1000):
        items[f"lens_{lens}"] = dict(original, camera=dict(original["camera"], lens_mm=float(lens)))
    items["spp_4096"] = dict(original, spp=4096)
    for key, offset in (("left", -1.), ("right", 1.)):
        v = deepcopy(original)
        for point in v["objects"]["hero"]["vertices"]:
            point[0] += offset
        items[key] = v
    for k, faces in [
        ("reorder", [[3,2,0], [2,1,0]]),
        ("cyclic", [[0,2,1], [0,3,2]]),
        ("flip", [[0,3,1], [1,3,2]]),
    ]:
        v = deepcopy(original)
        v["objects"]["hero"]["faces"] = faces
        items[k] = v
    return items


def main(base, out, check, centre=False):
    path = base/("facet" if centre else "flux")
    scenes = centre_cases() if centre else recipes()
    probes = ["split", "shortgap"]
    if not check:
        prepare(path, scenes)
        run(path, probes)
        for name in probes:
            collect(path, scenes, name)
    if read(path/"recipes.json") != scenes:
        raise ValueError("changed flux experiment")
    versions = {probe:read(base/"interfaces"/probe/"source.json") for probe in probes}
    data = checked(path, probes, versions)
    measure(data, out if centre else out/"diagonal")
    if centre:
        from review2 import details
        write(out/"facet.csv", list(details("facet", data)))


def cpu_test(base, check):
    src, path = base/"flux", base/"cpu-facet"
    cases = {"exit_16":recipes()["exit_16"]}
    b = "shortgap"
    if not check:
        plan = prepare(path, cases)
        previous = read(src/"plan.json")
        actual = read(src/"actual.json")
        for k, case in plan["cases"].items():
            if case != previous["cases"][k]:
                raise ValueError("changed CPU inputs")
            copy_file(src/(k+".f32"), path/(k+".f32"))
        (path/"actual.json").write_text(json.dumps({k:actual[k] for k in plan["cases"]}))
        copy_file(src/"reference.sha", path/"reference.sha")
        run(path, [b], device="cpu", cycles=False)
    source = read(path/b/"source.json")
    if (source["device"] != "cpu" or source["binary"] != read(src/b/"source.json")["binary"]
            or read(path/"recipes.json") != cases):
        raise ValueError("wrong CPU replay")
    scores = collect(path, cases, b, save=not check, relocated=check)
    if check and read(path/b/"scores.json") != scores:
        raise ValueError("CPU score drift")
    print("CPU", scores["exit_16"]["neo"], "Cycles", scores["exit_16"]["cycles"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--centre", action="store_true")
    actions.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.cpu:
        cpu_test(args.base, args.check)
    else:
        main(args.base, args.out, args.check, args.centre)
