"""Run both AgX display converters on every *identical* captured linear film, offline."""

import os
import subprocess
import sys
from pathlib import Path

from paired_pacing import save
from physics_r2_report import read


def build(studio=False, size=(1280, 720), *, exposure=0.0):
    src = Path("crates/neoblender-render/src").resolve()
    work = Path("target/single")
    imports = look = ""
    if studio:
        src = (work / "source-v105/crates/neoblender-render/src").resolve()
        # Frozen hero_dark and glass_dark both use this exact post-AgX look.
        shot = (src.parents[1] / "neoblender-kernel/src/shot.rs").read_text()
        start = shot.index("const PRODUCT_LOOK:")
        for preset in ("hero_dark", "glass_dark"):
            assert (
                "look: PRODUCT_LOOK"
                in shot.split(f'name: "{preset}"', 1)[1].split("name:", 1)[0]
            )
        imports = (
            "mod image { pub(crate) use super::ImageBuffer; }\n"
            + f'#[path="{src}/look.rs"] mod look;\n'
            + "use neoblender_ir::LookSettings;\n"
            + shot[start : shot.index("};", start) + 2]
            + "\n"
        )
        look = 'let mut ra = ra; look::apply_look(&mut ra, &PRODUCT_LOOK, std::env::var("NB_OFFLINE_SEED").unwrap().parse().unwrap());'

    deps = Path("target/core-v99/release/deps")
    code = (src / "pathtracer.rs").read_text()
    begin = code.index("const AGX_FLOOR_BOUND:")
    end = code.index("#[test]", begin)
    program = work / (
        "agx_studio.rs" if studio else f"agx_probe_{size[0]}_{size[1]}.rs"
    )
    program.write_text(
        f'#[path="{src}/tonemap.rs"] mod tonemap;\n'
        f'#[path="{src}/cache_dir.rs"] mod cache_dir;\n'
        + """
use tonemap::{display_rgba8,ViewTransform};
use rayon::prelude::*;
struct ImageBuffer {width:u32,height:u32,rgba:Vec<u8>}
"""
        + imports
        + code[begin:end]
        + """
fn main(){
    assert!(tonemap::agx_is_exact(),"Blender AgX LUT not found");
    let (w,h)=(1280,720);
    for name in std::env::args().skip(1) {
        let buf=std::fs::read(&name).unwrap();
        assert_eq!(buf.len(),w*h*12);
        let film: Vec<[f32;3]> = buf.chunks_exact(12).map(|c|
            std::array::from_fn(|j|f32::from_le_bytes(c[j*4..j*4+4].try_into().unwrap()))).collect();
        let ra=display_agx_floor(w as u32,h as u32,&film);
        assert_eq!((ra.width,ra.height),(1280,720));
        let mut dark=0;
        let mut diff=0;
        for (&c,rgba) in film.iter().zip(ra.rgba.chunks_exact(4)){
            if c.iter().all(|&x|x<=AGX_FLOOR_BOUND){ dark+=1; }
            let std=display_rgba8(c,ViewTransform::AgX,0.);
            diff+=rgba.iter().zip(std.iter()).filter(|(x,y)|x!=y).count();
        }
        if let Some(path)=std::env::var_os("NB_OFFLINE_RGBA"){
            """
        + look
        + """
            std::fs::write(path,&ra.rgba).unwrap();
        }
        println!("{} {}",dark,diff);
    }
}
"""
    )
    if size != (1280, 720):
        w, h = size
        assert not studio and 0 < w <= 16384 and 0 < h <= 16384
        text = program.read_text()
        assert text.count("(1280,720)") == 2
        program.write_text(text.replace("(1280,720)", f"({w},{h})"))
    if exposure:
        # Offline consistency only. Match the renderer's own f32 exposure
        # multiplication before sending both display paths the same film.
        assert not studio and -32 < exposure < 32
        marker = "        let ra=display_agx_floor("
        text = program.read_text()
        assert text.count(marker) == 1
        program = program.with_stem(program.stem + "_exposed")
        program.write_text(
            text.replace(
                marker,
                f"        let ev=({exposure!r}f32).exp2();\n"
                "        let film: Vec<[f32;3]>=film.into_iter().map(|p|p.map(|x|x*ev)).collect();\n"
                + marker,
            )
        )
    args = [
        "rustc",
        "--edition=2021",
        "-Clto=thin",
        "-Ccodegen-units=1",
        "-O",
        "-A",
        "dead_code",
        "-L",
        f"dependency={deps}",
    ]
    for crate in ("neoblender_ir", "rayon"):
        (lib,) = deps.glob(f"lib{crate}-*.rlib")
        args += ["--extern", f"{crate}={lib}"]
    exe = program.with_suffix("")
    subprocess.run([*args, program, "-o", exe], check=True)
    return exe


def report(d):
    inputs = read(d / "seed.csv")
    files = [
        d / r["scene"] / (r["mode"] + "_" + r["seed"]) / "linear.f32" for r in inputs
    ]
    result = subprocess.run(
        [build(), *files],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        env={**os.environ, "RAYON_NUM_THREADS": "2"},
    )
    rows = []
    for r, line in zip(inputs, result.stdout.splitlines(), strict=True):
        count, changed = map(int, line.split())
        rows.append(
            {
                "mode": r["mode"],
                "seed": r["seed"],
                "floor": count,
                "total": 1280 * 720,
                "channels_changed": changed,
            }
        )
    save(d / "agx.csv", rows)
    print(
        len(rows),
        "films",
        len(rows) * 1280 * 720,
        "pixels",
        sum(x["floor"] for x in rows),
        "floor",
        sum(x["channels_changed"] for x in rows),
        "differences",
    )
    assert all(r["channels_changed"] == 0 for r in rows)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
