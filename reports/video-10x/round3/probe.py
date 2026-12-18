"""Paired replay diagnostics. Timings here are exploratory, never used for speedups."""

import json
import sys
import itertools

import numpy as np
from PIL import Image
from deliver import part, settings, signature, tmp
from measure import film, reference, luma, psnr


def probe(name, scene, start, ids, configs, opts=None):
    spp, k, extent, _, params = settings(scene, "v3")
    opts = {} if opts is None else dict(opts)
    spp = opts.pop("spp", spp)
    params.update(opts)
    params.setdefault("", k)
    folder = tmp / name
    folder.mkdir(exist_ok=True)
    content = signature(scene, start, extent, params, spp)
    records = []
    for i in ids:
        for title, updates in configs.items():
            mode = dict(params, **updates)
            mode = {k: v for k, v in mode.items() if v is not None}
            count = 1 if i + 1 == start + extent else 2
            # Decode with the second frame when available. A one-frame
            # boundary still must have a valid decoded raster.
            for trial in itertools.count():
                path = folder / f"f{i:03}-{trial}.mp4"
                if path.exists():
                    continue
                if trial >= 24:
                    raise RuntimeError("too many probe attempts")
                row = part(folder, scene, start, extent, i, count, spp, mode, content, trial)
                if not row["exit"] and (row["valid"] or count == 1):
                    break
            for off, im in enumerate(film(path, range(count))):
                r = reference(scene, i + off)
                err = im.astype("f") - r
                fields = dict(
                    method=title,
                    frame=i + off,
                    psnr=psnr(err),
                    mae=float(np.abs(luma(err)).mean()),
                    settings=mode,
                )
                if scene == "classroom":
                    fields.update(top=psnr(err[:576]), desks=psnr(err[576:]), glint=psnr(err[810:, 1260:]))
                if scene == "duo":
                    fields.update(mirror=psnr(err[345:502, 704:1216]))
                print(
                    title,
                    i + off,
                    {key: round(v, 4) for key, v in fields.items() if isinstance(v, float)},
                    flush=True,
                )
                records.append(fields)
                Image.fromarray(im).save(folder / f"{title}-{i + off}.png")
    (folder / f"probe-{start}.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "classroom":
        for a, ids in [(0, [16]), (60, [103]), (120, [146]), (180, [187, 229])]:
            probe(
                sys.argv[2],
                "classroom",
                a,
                ids,
                {
                    "plain": {"MIRROR": None},
                    "virtual": {},
                    "small": {"PATCH": "432,288,224,384,24;1392,848,528,232,12"},
                },
            )
    else:
        probe(sys.argv[2], "duo", 0, [16], {"local": {"PATCH": None}, "mirror": {}})
