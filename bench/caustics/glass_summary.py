"""Select first-frame matches at an unchanged threshold. No interpolation, no seed shopping."""

from glass_gate import checks as water_checks
from glass_round import base, criteria, out, read, root
from score import csvfile, load
from transport_score import independent, score

order = ("perfume_glass", "whisky", "water", "ring")


def native_water(frames):
    threshold = score(load(independent / "ref.png"))
    table = []
    for r in frames:
        if r["scene"] != "water" or r["w"] != "640" or r["role"] in ("cycles", "original"):
            continue
        y = score(load(out / r["png"]))
        missed = [
            k for k in water_checks if (y[k] > threshold[k] if k.endswith("_p99") else y[k] < threshold[k])
        ]
        table.append(
            dict(
                tag=r["tag"],
                seed=r["seed"],
                passed=len(water_checks) - len(missed),
                misses=" ".join(missed),
                **{k: y[k] for k in water_checks},
            )
        )
    csvfile(
        root / "gate.csv",
        [
            dict(
                tag="independent", seed=8107, passed=11, misses="", **{k: threshold[k] for k in water_checks}
            ),
            *table,
        ],
    )
    return {r["tag"] for r in table if r["passed"] == 11}


def select(checks, eligible, cap=None):
    valid = [
        r
        for r in checks
        if r["role"] in ("previous", "registered")
        and r["tag"] in eligible
        and not r["misses"]
        and r["ratio_if_qualified"]
        and (cap is None or int(r["cycles_cap"]) == cap)
    ]
    # Highest qualified measured Cycles cap first, then fastest eligible implementation at that cap.
    return min(valid, key=lambda r: (-int(r["cycles_cap"]), float(r["neo_ms"])), default=None)


def scope(frames, good, edges, protect=True, sharp=False):
    old = next(r for r in frames if r["role"] == "previous")

    def ok(r):
        if r["role"] not in ("previous", "registered") or int(r["seed"]) != 42:
            return False
        if protect and any(float(r[k]) < float(old[k]) for k in criteria):
            return False
        tag = r["tag"]
        if "-r4map-" in tag:
            return False  # superseded experimental kernels
        if r["scene"] == "water":
            if r["w"] == "640":
                return tag in good
            if sharp:
                # In addition to all 5 image criteria, both pre-existing segments must pass.
                return all(float(edges[tag, g]["median_delta_width"]) <= 0 for g in ("all", "right9"))
        return True

    return {r["tag"] for r in frames if ok(r)}


def featured(rows):
    """Select the same headline in the four-way table and the paired crops."""
    for r in rows:
        if (
            r["scene"] == "water"
            and r["w"] == "1920"
            and any(
                t["scene"] == "water" and t["w"] == "1920" and t["policy"] == "verified" and t["ratio"]
                for t in rows
            )
        ):
            if r["policy"] == "verified":
                yield r
            continue
        if r["w"] != "1920":
            if r["policy"] == "same-tier":
                yield r
        elif r["policy"] == ("sharp" if r["scene"] == "water" else "matched"):
            # Do not substitute a faster, still-too-wide caustic.
            yield r


def material_qualification(checks, good, edges):
    """A five-metric pass alone must never put a failed water frame in the speed column."""
    for r in checks:
        tag = r["tag"]
        failed = []
        if r["role"] not in ("previous", "registered"):
            failed.append("control" if r["role"] == "original" else "diagnostic")
        if "-r4map-" in tag:
            failed.append("superseded")
        if r["scene"] == "water":
            if r["w"] == "640" and tag not in good:
                failed.append("dual_reference_11")
            elif r["w"] == "1920":
                failed.extend(
                    "width_" + g
                    for g in ("right9", "all")
                    if not float(edges[tag, g]["median_delta_width"]) <= 0
                )
        yield {
            **r,
            "material_misses": " ".join(failed),
            "ratio_if_qualified": "" if failed else r["ratio_if_qualified"],
        }


def water_triplets(material):
    """Extra cross-check. Never time a different seed in place of the registered first frame."""
    by_tag = {(v["tag"], v["cycles_cap"]): v for v in material if v["scene"] == "water"}
    for (tag, cap), v in by_tag.items():
        if not (tag.endswith("-42-1") and v["role"] == "registered" and v["ratio_if_qualified"]):
            continue
        for seed in (171, 353):
            alt = by_tag.get((tag.removesuffix("-42-1") + f"-{seed}-1", cap))
            if alt is None or alt["misses"] or alt["material_misses"] != "diagnostic":
                break
        else:
            yield v


def collect():
    raw = read(root / "quality.csv")
    matches = read(root / "five.csv")
    good = native_water(raw)
    edges = {(r["tag"], r["group"]): r for r in read(root / "edge.csv") if r["side"] == "both"}
    material = list(material_qualification(matches, good, edges))
    csvfile(root / "matches.csv", material)
    output = []
    for hd in (False, True):
        for n in order:

            def here(r, n=n, hd=hd):
                return r["scene"] == n and (int(r["w"]) == 1920) == hd

            old = next(r for r in read(base / "matched.csv") if here(r))
            frames = [r for r in raw if here(r)]
            checks = [r for r in matches if here(r)]
            prior = next(r for r in frames if r["role"] == "previous")
            assert old["tag"] == prior["tag"] and old["neo_ms"] == prior["first_ms"]
            original = next((r for r in frames if r["role"] == "original"), {})
            caps = [r["cap"] for r in frames if r["role"] == "cycles"]
            for policy in ("old-tier", "same-tier", "protect", "matched", "sharp", "verified"):
                if policy == "verified" and n != "water":
                    continue
                if (hd and policy in ("old-tier", "same-tier")) or (
                    policy == "sharp" and (n != "water" or not hd)
                ):
                    continue
                allowed = scope(
                    frames, good, edges, protect=policy in ("old-tier", "protect"), sharp=policy == "sharp"
                )
                target = None if policy not in ("old-tier", "same-tier") else int(old["highest_passed_cap"])
                panel = (
                    checks
                    if (hd and n == "water" and policy == "matched")
                    else [r for r in material if here(r)]
                )
                if policy == "verified":
                    panel = list(water_triplets(panel))
                    if not hd:
                        target = int(old["highest_passed_cap"])
                hit = select(panel, allowed, target)
                attempt = next(
                    (r for r in checks if hit and r["tag"] == hit["tag"] and r["cycles_cap"] == "8192"), {}
                )
                choice = next((r for r in frames if hit and r["tag"] == hit["tag"]), {})
                best = hit or {}
                row = dict(
                    scene=n,
                    w=old["w"],
                    policy=policy,
                    old_tag=old["tag"],
                    old_ms=old["neo_ms"],
                    old_ratio=old["matched_ratio"],
                    original_ms=original.get("first_ms", ""),
                    measured_caps=" ".join(caps),
                    tag=best.get("tag", ""),
                    cap=best.get("cycles_cap", ""),
                    qualified_ms=best.get("fastest_eligible_ms", ""),
                    new_ms=best.get("neo_ms", ""),
                    ratio=round(float(best["fastest_eligible_ms"]) / float(best["neo_ms"]), 7) if hit else "",
                    new_psnr=best.get("neo_psnr", ""),
                    cy_psnr=best.get("cycles_psnr", ""),
                    misses8192=attempt.get("misses", "unmeasured"),
                    gain_vs_previous=round(float(prior["first_ms"]) / float(best["neo_ms"]), 4)
                    if hit
                    else "",
                    gain_vs_original=round(float(original["first_ms"]) / float(best["neo_ms"]), 4)
                    if hit and original
                    else "",
                    **{
                        "vs_old_" + k: round(float(choice[k]) - float(prior[k]), 7) if hit else ""
                        for k in criteria
                    },
                )
                output.append(row)
                print(n, old["w"], policy, row["cap"], row["ratio"], row["tag"])
    csvfile(root / "summary.csv", output)
    return output


if __name__ == "__main__":
    collect()
