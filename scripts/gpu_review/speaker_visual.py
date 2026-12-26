"""CPU-only AgX conversion for the one surviving Speaker film. No render or queue entry point."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

import compare
from plan import HERE, check, data, digest, write
import cycles_policy
import raw_pair


SCENE = "speaker_light"
TICKET = SCENE + "-000-365"
SUMMARY = "d8ee32107fe055cc1a576bed8ca66260ef1fa2cf26e0b620ae287ebc0b0ed393"
LEASE = "ddae4f46d9a8baa68970eb1da5d2312c0990a002afa61e07ff20b0d71acee7ee"
RESOURCES = Path("/Applications/Blender.app/Contents/Resources/5.3")
CONFIG = RESOURCES / "datafiles/colormanagement/config.ocio"


def agx(rgb, cpu):
    film = np.array(rgb, dtype=np.float32, order="C", copy=True)
    cpu.applyRGB(film)
    check(np.isfinite(film).all(), "invalid OCIO output")
    return np.floor(np.clip(film, 0, 1) * 255 + .5).astype(np.uint8)


def surviving(source):
    ticket = source / "tickets" / TICKET
    check(source.name == SCENE and digest(source / "summary.json") == SUMMARY
          and digest(ticket / "lease.json") == LEASE, "expected the original stopped Speaker ticket")
    doc = data(source / "summary.json")
    meta = data(ticket / "lease.json")
    check(meta["device"] is True and meta["valid"] is False and not meta["competitors"]
          and [(c["log"], c["rc"]) for c in meta["commands"]] == [("cycles.log", 0), ("main.log", 1)],
          "unexpected stop")
    for name, sha in meta["files"].items():
        check(digest(ticket / name) == sha, "changed receipt")
    cy = data(ticket / "cycles.json")
    ref = doc["reference"]
    cycles_policy.validate(cy["sampling"], False)
    pose, = compare.jsonlines((ticket / "cycles.log").read_text(), "PRODUCT_VIEW ")
    check(cy["sample_range"] == [365, 128, 0, 128] and cy["adaptive"] and cy["denoised"]
          and cy["transport"] == ref["transport"] and cy["transport"]["res"] == [1280, 720]
          and cy["transport"]["view"] == dict(frame=0, camera="shot", view="AgX", look="None", exposure=0, gamma=1)
          and pose["camera"] == "shot" and pose["frame"] == 0 and not pose["compositor"] and not pose["transparent"],
          "unexpected view or sampling")
    sys.path.append(str(RESOURCES / "python/lib/python3.13/site-packages"))
    import PyOpenColorIO as ocio
    check(Path(ocio.__file__).resolve().is_relative_to(RESOURCES), "wrong OCIO package")
    cfg = ocio.Config.CreateFromFile(str(CONFIG))
    cpu = cfg.getProcessor("scene_linear", "sRGB", "AgX", ocio.TRANSFORM_DIR_FORWARD).getDefaultCPUProcessor()
    shape = 720, 1280, 3
    reference = compare.read(source / "reference/reference.rgb", shape, ref["linear_sha256"])
    path = source / "reference/reference.png"
    check(digest(path) == ref["display_sha256"], "changed reference PNG")
    with Image.open(path) as img:
        saved = np.array(img)
    check(np.array_equal(agx(reference, cpu), saved), "OCIO reference differs from the original PNG")
    rgb = compare.read(source / "365/cycles.rgb", shape, cy["rgb_sha256"])
    film = agx(rgb, cpu)
    box = data(HERE / "speaker.json")["boxes"]["shadow"]
    x, y, right, bottom = box
    check(["shadow", x, y, right-x, bottom-y] in ref["boxes"], "changed contact registration")
    shadow = np.s_[y:bottom, x:right]
    row = dict(seed=365, order=["cycles", "main"], images=dict(cycles=cy["rgb_sha256"]), png_sha256={},
               tickets={k: f"{SCENE}/tickets/{TICKET}" for k in ("cycles", "main")},
               linear_files=dict(cycles=f"{SCENE}/365/cycles.rgb"), linear=dict(cycles=compare.score(rgb, reference)),
               display_psnr_db=dict(cycles=raw_pair.display_psnr(film, saved)["db"]),
               receipts=dict(cycles=dict(sampling=cy["sampling"], actual_mean_spp=None)))
    result = {k: doc[k] for k in ("scene", "size", "seeds", "cap", "inputs", "binaries", "reference")}
    result.update(status="stopped", diagnostic_only=True, visual_only=True, timing_valid=False, rows=[row],
                  prior_roles=row["order"], original=SCENE, original_sha256=dict(summary=SUMMARY, leases={"365": LEASE}),
                  error="main Metal trace tile 198 exceeded 20 ms at 59.3949 ms. Candidate never started.",
                  pose=pose, contact_box=box, contact_psnr_db=raw_pair.display_psnr(film[shadow], saved[shadow])["db"],
                  display=dict(ocio=ocio.GetVersion(), cpu=True, config_sha256=digest(CONFIG), view="AgX",
                               display="sRGB", verified_reference=True, mismatched_channels=0))
    return result, film, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--write", action="store_true", help="write only into a fresh speaker_light-visual sibling")
    args = parser.parse_args()
    source = args.source.resolve()
    result, film, saved = surviving(source)
    print("CPU OCIO", result["display"], "contact PSNR dB", result["contact_psnr_db"])
    if not args.write:
        return
    out = source.with_name(SCENE + "-visual")
    out.mkdir()
    dest = out / "365"
    dest.mkdir()
    Image.fromarray(film).save(dest / "cycles.png")
    result["rows"][0]["png_sha256"]["cycles"] = digest(dest / "cycles.png")
    x, y, right, bottom = result["contact_box"]
    width, height = 2*(right-x), 2*(bottom-y)
    panel = Image.new("RGB", (2*width, height+24), "#161a21")
    for i, (name, arr) in enumerate((("Independent reference (2 x 256 spp)", saved), ("Cycles 5.3 (128 spp cap)", film))):
        ImageDraw.Draw(panel).text((i*width+4, 4), f"{name} | AgX 200%", fill="white")
        crop = Image.fromarray(arr[y:bottom, x:right]).resize((width, height), Image.Resampling.NEAREST)
        panel.paste(crop, (i*width, 24))
    panel.save(dest / "contact-200.png")
    result["contact_sha256"] = digest(dest / "contact-200.png")
    write(out / "summary.json", result)
    print(out)


if __name__ == "__main__":
    main()
