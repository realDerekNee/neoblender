"""Post-freeze lamp-distance experiment, measured separately from the main film."""

from pathlib import Path
import os, sys, subprocess, shutil, math
from lease import local_slot, root
from references import base, v, frames, key
from variants import src, lab, film
from evidence import load, score, table
from audit import rgb, blocks
import numpy as np
import movie

variant = os.environ.get("NB_TEST_PANEL", "contact")
assert variant in ("panel", "contact", "projected")
dst = base / variant
dest = dst / "stage"
# The eight fixed frames include both endpoints, F36 and its neighbours.
first = (1, 11, 21, 31, 36, 41, 51, 60)


def build():
    dst.mkdir(exist_ok=True, parents=True)
    with local_slot():
        path = lab / src
        assert path.resolve().is_relative_to(lab.resolve()) and path.is_file()
        source = subprocess.check_output(["git", "show", "4d6597d:" + src.as_posix()], text=True)
        pos = "        float r = sqrt(dot(perp,perp) + (l.a.w*l.a.w+l.b.w*l.b.w)/12.f);"
        assert source.count(pos) == 1
        i = source.index(pos)
        j = source.index("    }\n    if (inv_pdf <= 0.f && local_fog(P))", i)
        shader = (
            source[:i]
            + (v / "panel.metal.inc").read_text()
            + "        if(inv_pdf<=0.f) {\n"
            + source[i:j]
            + "        }\n"
            + source[j:]
        )
        if variant != "panel":
            shader = shader.replace(
                "|| FC_GRID || (P.liquid_extent.w>0.f && u0<0.5f)",
                "|| P.grid_steps>0u || (P.liquid_extent.w>0.f && u0<0.5f)",
            )
            shader = shader.replace(
                "if (FC_GRID) {\n            float nd", "if (P.grid_steps>0u) {\n            float nd"
            )
            if variant == "contact":
                shader = shader.replace("if(inv_pdf<=0.f) {", "if(inv_pdf<=0.f && P.grid_steps==0u) {")
        path.write_text(shader)
        (dst / src.name).write_text(shader)
        subprocess.run(
            ["cargo", "build", "--release", "--offline", "--locked", "-j", "2", "--example", "volume_frames"],
            cwd=lab,
            check=True,
            env=dict(os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8"),
        )
        shutil.copy2(lab / "target/release/examples/volume_frames", dst / "volume_frames")


def render(indices):
    movie.examples = dst
    ledger = dest / "cost.jsonl"
    seen = {int(r["name"]) + 1 for r in load(ledger)} if ledger.exists() else set()
    todo = [i for i in indices if i not in seen]
    for j in range(0, len(todo), 8):
        items = [(f"{i-1:03d}", (film / "stage" / f"{i-1:03d}.nb").read_text()) for i in todo[j : j + 8]]
        movie.render(dest, items, 112)


def report(out):
    rows = []
    for cand in load(dest / "cost.jsonl"):
        i = int(cand["name"]) + 1
        p = dest / (cand["name"] + ".png")
        old = base / "film/stage" / p.name
        assert old.with_suffix(".nb").read_bytes() == p.with_suffix(".nb").read_bytes()
        prev = next(r for r in load(old.parent / "cost.jsonl") if r["name"] == cand["name"])
        ref = root / "hero" / key("stage", i) / "reference-2048.png"
        if not ref.exists():
            ref = ref.with_name("reference-1024.png")
        if not ref.exists() and i in (1, 60):
            ref = root / "check" / f"stage-{i:02d}" / "reference-1024.png"
        if not ref.exists():
            continue
        for tag, f, r in [("film", old, prev), (variant, p, cand)]:
            e = rgb(f) - rgb(ref)
            b = blocks(e)
            ind = np.unravel_index(np.argmax(abs(b)), b.shape)
            a = e[40:234, 120:461, :]
            row = dict(
                frame=i,
                version=tag,
                spp=112,
                ref=int(ref.stem.split("-")[-1]),
                first=r["first"],
                ms=r["total"],
                **score(f, ref),
                worst=b[ind],
                tip=e[132:144, 240:252, 0].mean(),
                lit_mae=np.abs(a).mean(),
                lit_rmse=np.sqrt((a * a).mean()),
                lit_outliers=(abs(a).max(2) > 12).sum(),
            )
            rows.append(row)
            print(
                i,
                tag,
                round(r["total"]),
                round(row["lit_rmse"], 3),
                row["psnr"],
                round(row["tip"], 2),
                flush=True,
            )
    assert rows
    table(out / (variant + ".csv"), rows)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "build":
            build()
        elif task == "sample":
            render(first)
        elif task == "other":
            render(frames)
        else:
            report(Path(task))
