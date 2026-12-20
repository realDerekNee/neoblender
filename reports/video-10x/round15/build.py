"""Build R15 on verified private sources from the independent R8 port."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess as sp
import sys

here = Path(__file__).resolve().parent
old = here.parent / "round14"
work = here.parents[2] / ".experiment/r15"
anchor = work.parent / "r14/r8/src"
src = work / "src"
core = src / "crates/neoblender-render/src"
sys.path.insert(0, str(old))
import pre14  # noqa: E402


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def edit(s, before, after):
    assert s.count(before) == 1, before
    return s.replace(before, after)


def replace(s, start, end, value):
    i = s.index(start)
    return s[:i] + value + "\n" + s[s.index(end, i):]


def build(name, tiers):
    assert name.isalnum()
    exe = work / name
    record = here / (name + "-build.json")
    assert not exe.exists() and not record.exists()
    prefix, low, mid, high, fine = tiers
    assert 2 < prefix < low < mid < high < fine <= 256
    assert fine > 64
    base = json.loads((old / "r8/candidate-build.json").read_text())
    assert all(sha(anchor / f) == h for f, h in base["files"].items())
    # Reuse only Cargo's object cache between development binaries. Regenerate
    # all patched sources from the R8 archive for every invocation.
    shutil.copytree(anchor, src, ignore=shutil.ignore_patterns("target"), dirs_exist_ok=True)
    assert all(sha(src / f) == h for f, h in base["files"].items())
    metal = core / "metal_temporal.metal"
    spatial = metal.read_text().split("// No radiance from the downsampled")[1]
    pre14.add(core, here, edit, replace)
    text = metal.read_text() + "\n// No radiance from the downsampled" + spatial
    text = edit(text, "    if(spec>.12f && (boundary", (here / "detail.metal").read_text()
                + "    if(spec>.12f && (boundary")
    text = edit(text, "        if(reject<.999f){", """        if(p.weights.w>0.f) {
            // There is no second blur on a bevel, specular ridge, or
            // disocclusion. History is restricted to the same flat sheet.
            reject=max(reject, max(smoothstep(.03f,.09f,spec),smoothstep(.08f,.27f,risk)));
            reject=max(reject, smoothstep(.0007f,.015f,contrast));
            if(seam) reject=1.f;
        }
        if(reject<.999f){""")
    text = edit(text, "        sum.xyz+=gain*", """        if(p.weights.w>0.f)gain=0.f;
        sum.xyz+=gain*""")
    metal.write_text(text)
    rs = core / "metal_temporal.rs"
    text = edit(rs.read_text(), "    prior_view: Option<View>,",
                "    prior_view: Option<View>,\n    pub(crate) surface_history: bool,")
    text = edit(text, "            prior_view: None,", "            prior_view: None,\n            surface_history: false,")
    text = edit(text, "let accumulate = live > 0", "let accumulate = self.surface_history && live > 0")
    text = edit(text, "        if self.sums.is_none() {", "        if accumulate && self.sums.is_none() {")
    text = edit(text, "            frame.left=self.prior_view.unwrap_or(frame.camera);",
                "            frame.left=self.prior_view.unwrap_or(frame.camera);\n"
                "            frame.weights[0]=budget.limits()[1] as f32;")
    text = edit(text, "        let mut p = self.params(cam, pair);",
                "        let mut p = self.params(cam, pair);\n"
                "        if classify.is_some() { p.weights[3]=u32::from(self.surface_history) as f32; }")
    text = edit(text, "Stratum::MovingAndEdges => [64,40,12,4],",
                f"Stratum::MovingAndEdges if self.detail=={fine} => [{fine},{high},{mid},{low}],\n"
                "            Stratum::MovingAndEdges => [64,40,12,4],")
    rs.write_text(text)
    path = core / "video_temporal.rs"
    text = edit(path.read_text(), "    resolve.spatial(gpu,&key)?;",
                "    if !resolve.surface_history { resolve.spatial(gpu,&key)?; }")
    text = edit(text, "    let (budget,repair_spp)=(Budget {\n        prefix:2,detail:64,stratum,coarse:4,divisor:6,\n    },0);",
                """    // World-space reuse assumes that even occluders outside
    // the image are stationary. Changes fall back to the motion-safe B filter.
    resolve.surface_history=frames.iter().all(|f| {
        f.object_world==frames[0].object_world && f.bone_world==frames[0].bone_world
          && f.object_aabb==frames[0].object_aabb && f.scene_aabb==frames[0].scene_aabb
    }) && scene.animations.is_empty();
    let (prefix,detail)=if resolve.surface_history { (PREFIX,TOP) } else { (2,64) };
    let (budget,repair_spp)=(Budget {prefix,detail,stratum,coarse:4,divisor:6},0);
    eprintln!("r15 surface_history={} prefix={} detail={}",resolve.surface_history,prefix,detail);"""
                .replace("PREFIX", str(prefix)).replace("TOP", str(fine)))
    text = edit(text, "                        u32::from(budget.accumulates()) as f32,\n                        0.,",
                "                        u32::from(budget.accumulates()) as f32,\n"
                "                        u32::from(resolve.surface_history) as f32,")
    path.write_text(text)
    sp.run(["cargo", "build", "--offline", "--locked", "--release", "-j", "4",
            "-p", "neoblender-cli", "--example", "film"], cwd=src, check=True)
    shutil.copy2(src / "target/release/examples/film", exe)
    out = dict(parent=sha(old / "r8/candidate-build.json"), head=base["head"], exe=sha(exe),
               still=tiers, moving=[2, 4, 12, 40, 64],
               files={f: sha(src / f) for f in base["files"]},
               generator={k: sha(here / k) for k in ["build.py", "detail.metal", "prefix.metal"]},
               adapter=sha(old / "pre14.py"))
    with record.open("x") as f:
        print(json.dumps(out, indent=2), file=f)


if __name__ == "__main__":
    build(sys.argv[1], tuple(map(int, sys.argv[2:])))
