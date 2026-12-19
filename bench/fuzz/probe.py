"""Build R2 on a committed snapshot. Optional explicit legacy SSS extension."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'physics'))
from build import build, here, work

SSS = """
        use neoblender_render::pathtracer::{render_pathtrace_legacy_sss, LegacySubsurface};
        let mut profiles = std::collections::BTreeMap::new();
        for (key, ob) in v["objects"].as_object().unwrap() {
            if ob["node"] == "sss" {
                let scale = (ob["scale"].as_f64().unwrap() / v["metres"].as_f64().unwrap()) as f32;
                profiles.insert(key.clone(), LegacySubsurface {
                    radius: [scale, scale * 0.2, scale * 0.1],
                    weight: ob["sss"].as_f64().unwrap() as f32,
                });
            }
        }
        let (_, stats) = if profiles.is_empty() {
            render_pathtrace_with_stats(&scene, &frame, &opts)
        } else {
            render_pathtrace_legacy_sss(&scene, &frame, &opts, &profiles).unwrap()
        };
"""


def compile_probe(name, ref, sss):
    if not name.isidentifier() or not name.isascii():
        raise ValueError(name)
    if not sss:
        (work/(name+".sss")).unlink(missing_ok=True)
        build(name, revision=ref)
        return
    old = "        let (_, stats) = render_pathtrace_with_stats(&scene, &frame, &opts);"
    template = (here/"probe.rs").read_text()
    if template.count(old) != 1:
        raise ValueError("check probe entry")
    build(name, revision=ref, custom=template.replace(old, SSS))
    # physics.build uses a -motion suffix for any custom probe.
    for suffix in ("", ".sha"):
        shutil.move(work/(name+"-motion"+suffix), work/(name+suffix))
    (work/(name+".sss")).write_text((work/(name+".sha")).read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("ref")
    p.add_argument("--sss", action="store_true")
    args = p.parse_args()
    compile_probe(args.name, args.ref, args.sss)
